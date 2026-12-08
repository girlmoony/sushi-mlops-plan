"""
两段式 pair 专家：训练 + 阈值校准 + 推理
=====================================================================
主模型（stage 1）不动。只有当主模型的 top-1/top-2 恰好是同一个登记 pair，
且两者概率差 < tau_margin 时，才交给专家（stage 2）在这两类之间重判；
专家对改判结果的置信度 > tau_conf 才覆盖主模型。

专家 = 冻结的主模型 backbone + 一个小分类头（每个 pair 类一个输出）。
backbone 完全不更新，主模型和专家共用同一次 backbone 前向，部署时只多一个很小的 FC。
专家 ckpt 里只存这个小 head。

结构上的保证：gate 只在这一对占了 top-2 时触发，所以真实类别不在 pair 里的样本
本来就已经错了，改判也不会让它"由对变错"。非 pair 类的精度不受影响。

步骤
  1) 训练专家（只用 pair 类的数据，按类别区分增强）
     python pair_expert.py train --data DATA --main_ckpt main.pth --out expert.pth
  2) 在 val（建议用店铺数据）上校准两个阈值
     python pair_expert.py calibrate --data DATA --main_ckpt main.pth --expert_ckpt expert.pth \
            --calib_dir DATA/val --out gate.json
  3) 评估（用另一份数据，不要用校准时的数据）
     python pair_expert.py evaluate --data DATA --main_ckpt main.pth --expert_ckpt expert.pth \
            --gate gate.json --eval_dir DATA/test
  4) 合并成一个部署模型（主模型 + 专家 head + 阈值），保存 .pth 并导出 ONNX
     python pair_expert.py export --data DATA --main_ckpt main.pth --expert_ckpt expert.pth \
            --gate gate.json --out merged.pth --onnx merged.onnx --check_dir DATA/val
     输入/输出与原模型相同（图片 → 400 类 softmax），现场推理程序不用改。
数据：ImageFolder 结构（DATA/train/<class>/*.png），类名 = 文件夹名
"""
import argparse, json, math, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import ImageFilter
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import timm

# ---------------- 配置：易混 pair / 组（可 3 类以上一组） ----------------
PAIRS = [
    ["hotate", "aburi_hotate"],
    ["maguro", "bincho"],
    ["ika", "engawa"],
    # ... 共 14 组
]

# 每个类的增强"敏感点"。没写的类用 default
#   color   : 靠颜色区分 → 不做 hue/saturation 变化
#   texture : 靠白色上的细纹理区分 → 不做模糊，亮度/对比度变化很小
#   local   : 靠局部特征（焦痕等）区分 → 随机裁剪不能裁太小
AUG_PROFILE = {
    "maguro": {"color"}, "bincho": {"color"},
    "ika": {"texture"}, "engawa": {"texture"},
    "hotate": {"local"}, "aburi_hotate": {"local"},
}

SIZE = 256
NORM = transforms.Normalize([0.5] * 3, [0.5] * 3)  # tf_efficientnet_lite 的归一化，需与主模型一致


# ---------------- 按类别区分的增强 ----------------
class RandomBlur:
    def __init__(self, p=0.2, r=(0.1, 1.0)):
        self.p, self.r = p, r

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(random.uniform(*self.r))) if random.random() < self.p else img


def make_train_tf(flags):
    scale = (0.8, 1.0) if "local" in flags else (0.6, 1.0)
    if "texture" in flags:
        jitter = transforms.ColorJitter(brightness=0.08, contrast=0.08)
    elif "color" in flags:
        jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15)  # 无 hue/saturation
    else:
        jitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.03)
    ops = [transforms.RandomResizedCrop(SIZE, scale=scale, ratio=(0.9, 1.1)),
           transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),  # 俯拍，上下翻转也合理
           jitter]
    if "texture" not in flags:
        ops.append(RandomBlur())
    return transforms.Compose(ops + [transforms.ToTensor(), NORM])


EVAL_TF = transforms.Compose([transforms.Resize(SIZE), transforms.CenterCrop(SIZE), transforms.ToTensor(), NORM])


class PairDataset(Dataset):
    """只取 pair 类的图片；按真实类别选择增强"""

    def __init__(self, root, class_to_idx, pair_classes, train):
        base = datasets.ImageFolder(root)
        assert base.class_to_idx == class_to_idx, "类别顺序必须与主模型一致"
        self.samples = [(p, y) for p, y in base.samples if y in pair_classes]
        idx_to_name = {v: k for k, v in class_to_idx.items()}
        self.tf = {y: (make_train_tf(AUG_PROFILE.get(idx_to_name[y], set())) if train else EVAL_TF)
                   for y in pair_classes}
        self.loader = base.loader

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        return self.tf[y](self.loader(p)), y


# ---------------- 模型 ----------------
def load_model(ckpt, num_classes):
    m = timm.create_model("tf_efficientnet_lite1", num_classes=num_classes)
    sd = torch.load(ckpt, map_location="cpu")
    m.load_state_dict(sd.get("state_dict", sd))
    return m


def build_groups(class_to_idx, pairs):
    """group_of[c] = 组编号（非 pair 类为 -1）；group_mask[c] = 与 c 同组的类"""
    C = len(class_to_idx)
    group_of = torch.full((C,), -1, dtype=torch.long)
    group_mask = torch.zeros(C, C, dtype=torch.bool)
    for gi, g in enumerate(pairs):
        ids = [class_to_idx[n] for n in g]
        for i in ids:
            group_of[i] = gi
            group_mask[i, ids] = True
    return group_of, group_mask, sorted(int(i) for i in (group_of >= 0).nonzero())


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def features(model, x):
    """backbone 输出的 1280 维特征（GAP 之后、FC 之前）"""
    return model.forward_head(model.forward_features(x), pre_logits=True)


class ExpertHead(nn.Module):
    """冻结 backbone 之上的小分类头：每个 pair 类一个 logit（14 对 → 28 个输出）。
    输出补齐成 400 类方便与主模型对照，非 pair 类填 -1e4。"""

    def __init__(self, feat_dim, num_classes, pair_cls, init_fc=None):
        super().__init__()
        self.fc = nn.Linear(feat_dim, len(pair_cls))
        self.register_buffer("cls_idx", torch.tensor(pair_cls, dtype=torch.long))
        self.C = num_classes
        if init_fc is not None:
            with torch.no_grad():
                self.fc.weight.copy_(init_fc.weight[pair_cls])
                self.fc.bias.copy_(init_fc.bias[pair_cls])

    def forward(self, f):
        out = f.new_full((f.shape[0], self.C), -1e4)
        return out.index_copy(1, self.cls_idx, self.fc(f))


# ---------------- 1) 训练专家 ----------------
def train(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c2i = datasets.ImageFolder(f"{args.data}/train").class_to_idx
    C = len(c2i)
    _, group_mask, pair_cls = build_groups(c2i, PAIRS)

    tr = PairDataset(f"{args.data}/train", c2i, set(pair_cls), train=True)
    va = PairDataset(f"{args.data}/val", c2i, set(pair_cls), train=False)

    # 难样本加权：主模型在 pair 内 margin 小（或错）的训练图多采样
    main = load_model(args.main_ckpt, C).to(dev).eval()
    w = torch.ones(len(tr))
    if args.hard_boost > 1:
        eval_view = PairDataset(f"{args.data}/train", c2i, set(pair_cls), train=False)
        ms = []
        with torch.no_grad():
            for x, y in DataLoader(eval_view, args.bs, num_workers=args.workers):
                lg = main(x.to(dev)).masked_fill(~group_mask[y].to(dev), -1e4)
                p = lg.softmax(1)
                p_true = p.gather(1, y.to(dev)[:, None]).squeeze(1)
                p_other = p.masked_fill(F.one_hot(y.to(dev), C).bool(), 0).amax(1)
                ms.append((p_true - p_other).cpu())
        ms = torch.cat(ms)
        w[ms < args.hard_margin] = args.hard_boost
        print(f"hard samples: {(ms < args.hard_margin).sum().item()} / {len(tr)}")
    for p in main.parameters():
        p.requires_grad_(False)  # backbone 和主 FC 完全冻结；main 一直是 eval()，BN 统计量也不变

    sampler = WeightedRandomSampler(w, len(tr), replacement=True)
    tr_dl = DataLoader(tr, args.bs, sampler=sampler, num_workers=args.workers, drop_last=True)
    va_dl = DataLoader(va, args.bs, num_workers=args.workers)

    # 只训练这个小 head（28 个输出），用主模型 FC 的对应行初始化 → 起点 = 主模型
    head = ExpertHead(main.num_features, C, pair_cls, main.get_classifier()).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(tr_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    gm = group_mask.to(dev)

    best = -1
    for ep in range(args.epochs):
        head.train()
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            with torch.no_grad():
                f = features(main, x)  # 每个 epoch 增强都不同，所以每次都要重新算特征（只前向，不更新）
            m = gm[y]
            logp = head(f).masked_fill(~m, -1e4).log_softmax(1)  # 只在组内做 softmax
            # label smoothing 只分配给组内其他类
            eps = 0.05
            tgt = m.float() * (eps / (m.sum(1, keepdim=True) - 1).clamp(min=1))
            tgt.scatter_(1, y[:, None], 1 - eps)
            loss = -(tgt * logp.masked_fill(~m, 0)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        head.eval()
        correct = n = 0
        with torch.no_grad():
            for x, y in va_dl:
                x, y = x.to(dev), y.to(dev)
                correct += (head(features(main, x)).masked_fill(~gm[y], -1e4).argmax(1) == y).sum().item()
                n += len(y)
        acc = correct / max(n, 1)
        print(f"[ep {ep}] loss={loss.item():.4f}  val within-group acc={acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"head": head.state_dict(), "pair_cls": pair_cls, "pairs": PAIRS}, args.out)
    print(f"best within-group acc={best:.4f} -> {args.out}")


# ---------------- 部署用的 gating（不用 TopK/Where/if，可转 ONNX → CVflow） ----------------
# calibrate / evaluate / 合并后的模型全部用同一个 Gate，保证阈值含义一致。
K_SHARP = 1000.0


def pair_index(c2i, pairs):
    idx = []
    for g in pairs:
        assert len(g) == 2, f"部署用 gating 只支持两类一组：{g}"
        idx.append((c2i[g[0]], c2i[g[1]]))
    return idx


class Gate(nn.Module):
    """输入主模型 400 类概率 p 和专家 logits e2（每对 [a,b]），输出改写后的 400 类概率。
    条件（全部满足才改写这一对）：
      p_a + p_b > tau_mass                  这一对占了 top-2（替代 TopK）
      |p_a - p_b| < tau_margin              主模型拿不准
      |q_a - q_b| > 2*tau_conf - 1          专家有把握（q 是专家在这两类之间的概率）
    改写：p_a, p_b ← (p_a+p_b) * (q_a, q_b)。两者之和不变，其他类完全不变。"""

    def __init__(self, pair_idx, C, tau_mass, tau_margin, tau_conf, variant="cmp"):
        super().__init__()
        K = len(pair_idx)
        S = torch.zeros(C, 2 * K); P = torch.zeros(2 * K, K); D = torch.zeros(2 * K, K); B = torch.zeros(2 * K)
        for k, (a, b) in enumerate(pair_idx):
            S[a, 2 * k] = S[b, 2 * k + 1] = 1
            P[2 * k, k] = P[2 * k + 1, k] = 1
            D[2 * k, k], D[2 * k + 1, k] = 1, -1
            B[2 * k + 1] = 1
        for n, t in dict(S=S, P=P, D=D, B=B).items():
            self.register_buffer(n, t)
        self.tau_mass, self.tau_m2, self.tau_c2 = float(tau_mass), float(tau_margin) ** 2, float(2 * tau_conf - 1) ** 2
        self.variant = variant

    def _gt(self, x, t):
        if self.variant == "cmp":
            return (x > t).float()
        return torch.clamp((x - t) * K_SHARP, 0, 1)

    def forward(self, p, e2, return_mask=False):
        pp = p @ self.S                                  # [N,2K] (p_a, p_b)
        mass = pp @ self.P                               # [N,K]  p_a + p_b
        diff = pp @ self.D                               # [N,K]  p_a - p_b
        q = torch.sigmoid(e2 @ self.D) @ self.D.t() + self.B  # [N,2K] (q_a, 1-q_a)
        qd = q @ self.D
        m = (self._gt(mass, self.tau_mass)
             * self._gt(self.tau_m2 - diff * diff, 0.0)
             * self._gt(qd * qd - self.tau_c2, 0.0))     # [N,K]
        out = p + ((mass @ self.P.t()) * q - pp) * (m @ self.P.t()) @ self.S.t()
        return (out, m) if return_mask else out


class GatedSushiNet(nn.Module):
    """合并后的部署模型：主模型（backbone + 400 类 FC，原样）+ 专家小 head + Gate（阈值是常量）。
    输入/输出与原模型相同：图片 → 400 类。backbone 只跑一次。"""

    def __init__(self, main, expert_head, pair_idx, gate_cfg, variant="cmp", output="prob"):
        super().__init__()
        self.main = main
        C = main.get_classifier().out_features
        # 把专家 head 的行按 (a0,b0,a1,b1,...) 重新排列，存成普通 Linear
        slot = {c: i for i, c in enumerate(expert_head.cls_idx.tolist())}
        rows = [slot[c] for a, b in pair_idx for c in (a, b)]
        self.expert_fc = nn.Linear(expert_head.fc.in_features, len(rows))
        with torch.no_grad():
            self.expert_fc.weight.copy_(expert_head.fc.weight[rows])
            self.expert_fc.bias.copy_(expert_head.fc.bias[rows])
        self.gate = Gate(pair_idx, C, gate_cfg["tau_mass"], gate_cfg["tau_margin"], gate_cfg["tau_conf"], variant)
        self.output = output

    def forward(self, x):
        f = features(self.main, x)
        p = F.softmax(self.main.get_classifier()(f), dim=1)
        out = self.gate(p, self.expert_fc(f))
        if self.output == "logprob":  # 现场若在模型外再做 softmax，用这个：softmax(logprob) = prob
            return torch.log(torch.clamp(out, min=1e-12))
        return out


# ---------------- 校准 / 评估的公共部分 ----------------
@torch.no_grad()
def collect(main, expert, loader, dev):
    """缓存主模型概率与专家 logits（backbone 只跑一次），校准时不必重复前向"""
    P, E, Y = [], [], []
    for x, y in loader:
        f = features(main, x.to(dev))
        P.append(main.get_classifier()(f).softmax(1).cpu())
        E.append(expert(f).cpu())
        Y.append(y)
    return torch.cat(P), torch.cat(E), torch.cat(Y)


def simulate(P, E, Y, pair_idx, tmass, tm, tc):
    cols = [c for a, b in pair_idx for c in (a, b)]
    gate = Gate(pair_idx, P.shape[1], tmass, tm, tc, "cmp")
    out, m = gate(P, E[:, cols], return_mask=True)
    base, pred = P.argmax(1), out.argmax(1)
    base_ok, new_ok = base == Y, pred == Y
    return {"tau_mass": tmass, "tau_margin": tm, "tau_conf": tc, "gated": int(m.sum()),
            "changed": int((base != pred).sum()),
            "pos_flip": int((~base_ok & new_ok).sum()), "neg_flip": int((base_ok & ~new_ok).sum()),
            "acc_base": base_ok.float().mean().item(), "acc_new": new_ok.float().mean().item()}


def _setup(args, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    c2i = datasets.ImageFolder(f"{args.data}/train").class_to_idx
    C = len(c2i)
    main = load_model(args.main_ckpt, C).to(dev).eval()
    ck = torch.load(args.expert_ckpt, map_location="cpu")
    expert = ExpertHead(main.num_features, C, ck["pair_cls"]).to(dev).eval()
    expert.load_state_dict(ck["head"])
    return dev, c2i, pair_index(c2i, PAIRS), main, expert


def _loader(path, c2i, args):
    ds = datasets.ImageFolder(path, EVAL_TF)
    assert ds.class_to_idx == c2i
    return DataLoader(ds, args.bs, num_workers=args.workers)


# ---------------- 2) 校准阈值 ----------------
def calibrate(args):
    dev, c2i, pidx, main, expert = _setup(args)
    P, E, Y = collect(main, expert, _loader(args.calib_dir, c2i, args), dev)
    rows = [simulate(P, E, Y, pidx, tmass, tm, tc)
            for tmass in [0.8, 0.9, 0.95]
            for tm in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01]
            for tc in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]]
    ok = [r for r in rows if r["neg_flip"] <= args.max_neg_flip]
    best = max(ok, key=lambda r: (r["pos_flip"] - r["neg_flip"], -r["neg_flip"], -r["gated"]))
    for r in sorted(rows, key=lambda r: (r["neg_flip"] - r["pos_flip"], r["gated"]))[:10]:
        print(r)
    print("chosen:", best)
    if best["pos_flip"] <= best["neg_flip"]:
        print("注意：专家没有净收益，建议不要上线，或先改进专家")
    json.dump({k: best[k] for k in ("tau_mass", "tau_margin", "tau_conf")}, open(args.out, "w"))


# ---------------- 3) 评估 ----------------
def evaluate(args):
    dev, c2i, pidx, main, expert = _setup(args)
    g = json.load(open(args.gate))
    P, E, Y = collect(main, expert, _loader(args.eval_dir, c2i, args), dev)
    print(simulate(P, E, Y, pidx, g["tau_mass"], g["tau_margin"], g["tau_conf"]))


# ---------------- 4) 合并 + 导出 ----------------
@torch.no_grad()
def export(args):
    """主模型 + 专家 head + 阈值 → 一个模型。保存 .pth，并（可选）导出 ONNX。"""
    dev, c2i, pidx, main, expert = _setup(args, dev="cpu")
    g = json.load(open(args.gate))
    net = GatedSushiNet(main, expert, pidx, g, args.variant, args.output).eval()

    # 检查 1：用真实图片对比"合并模型"和"主模型"——只有触发的样本会变，其他类概率完全不变
    if args.check_dir:
        ds = datasets.ImageFolder(args.check_dir, EVAL_TF)
        x = torch.stack([ds[i][0] for i in range(0, len(ds), max(1, len(ds) // 64))])
        f = features(main, x)
        p = F.softmax(main.get_classifier()(f), 1)
        out, m = net.gate(p, net.expert_fc(f), return_mask=True)
        cols = sorted({c for ab in pidx for c in ab})
        others = torch.ones(p.shape[1], dtype=torch.bool); others[cols] = False
        d = (out - p)[:, others].abs()
        print(f"check: {len(x)} imgs, gated={int(m.sum())}, top1 changed={int((out.argmax(1) != p.argmax(1)).sum())}, "
              f"non-pair max diff={(d.max().item() if d.numel() else 0.0):.2e}")

    torch.save({"state_dict": net.state_dict(), "pairs": PAIRS, "pair_idx": pidx, "gate": g,
                "variant": args.variant, "output": args.output}, args.out)
    print(f"saved merged model -> {args.out}")

    if args.onnx:
        dummy = torch.randn(1, 3, SIZE, SIZE)
        torch.onnx.export(net, dummy, args.onnx, opset_version=args.opset, input_names=["input"],
                          output_names=["output"], dynamo=False)
        try:
            import onnx, onnxruntime as ort
            model = onnx.load(args.onnx); onnx.checker.check_model(model)
            o = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"]).run(None, {"input": dummy.numpy()})[0]
            print("ONNX ops:", sorted({n.op_type for n in model.graph.node}))
            print(f"onnxruntime vs torch max diff: {np.abs(o - net(dummy).numpy()).max():.2e}")
        except ImportError:
            print("（未安装 onnx/onnxruntime，跳过 ONNX 检查）")
        print(f"exported ONNX -> {args.onnx}")


def load_merged(path, num_classes):
    """读回合并后的 .pth（需要本文件里的 GatedSushiNet 定义）"""
    ck = torch.load(path, map_location="cpu")
    main = timm.create_model("tf_efficientnet_lite1", num_classes=num_classes)
    head = ExpertHead(main.num_features, num_classes, sorted({c for ab in ck["pair_idx"] for c in ab}))
    net = GatedSushiNet(main, head, [tuple(ab) for ab in ck["pair_idx"]], ck["gate"], ck["variant"], ck["output"])
    net.load_state_dict(ck["state_dict"])
    return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "calibrate", "evaluate", "export"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--main_ckpt", required=True)
    ap.add_argument("--expert_ckpt")
    ap.add_argument("--calib_dir")
    ap.add_argument("--eval_dir")
    ap.add_argument("--gate")
    ap.add_argument("--out", default="expert.pth")
    ap.add_argument("--pairs", help="覆盖 PAIRS，如 'a,b;c,d'")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3, help="只训练 head，可比整体微调大")
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay；过拟合时调大")
    ap.add_argument("--hard_boost", type=float, default=3.0, help="难样本采样倍率，1=关闭")
    ap.add_argument("--hard_margin", type=float, default=0.5)
    ap.add_argument("--max_neg_flip", type=int, default=0, help="校准时允许的'对改错'上限")
    ap.add_argument("--workers", type=int, default=4)
    # export
    ap.add_argument("--onnx", help="同时导出 ONNX 的路径")
    ap.add_argument("--opset", type=int, default=11)
    ap.add_argument("--variant", choices=["cmp", "clip"], default="cmp", help="按 CVflow 测试结果选择")
    ap.add_argument("--output", choices=["prob", "logprob"], default="prob",
                    help="prob=直接输出 softmax 概率；logprob=现场模型外还会再做 softmax 时用")
    ap.add_argument("--check_dir", help="export 时用这些图检查其他类是否完全不变（如 DATA/val）")
    a = ap.parse_args()
    if a.pairs:
        PAIRS = [g.split(",") for g in a.pairs.split(";")]
    {"train": train, "calibrate": calibrate, "evaluate": evaluate, "export": export}[a.mode](a)
