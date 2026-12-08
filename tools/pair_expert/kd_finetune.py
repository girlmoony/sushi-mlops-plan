"""
易混 pair 定向微调：旧模型做 teacher（LwF/KD）+ pair 类过采样 + 小学习率
-----------------------------------------------------------------------------
数据结构：ImageFolder（root/train/<class>/xxx.jpg, root/val/<class>/...）
模型：timm tf_efficientnet_lite1（如果是自研/TF 模型，替换 build_model 即可）

核心思路
  loss = CE_logit_adjusted(student, y)                     # 学正确标签
       + alpha * KD(student, teacher, 屏蔽本 pair 的 logits)  # 其余类的输出分布向旧模型看齐
  - pair 样本：KD 时把 pair 内两类的 logit 屏蔽掉 → 旧模型在 pair 上的"错误倾向"不会被蒸馏，
    但它对其他 398 类的分布（dark knowledge）照样保留
  - 过采样只增加 pair 的梯度份量；logit adjustment 抵消过采样带来的先验偏移
    （否则模型会倾向于把其他类也预测成 pair 类）
  - BN 冻结：过采样改变了 batch 统计量，不冻结会让所有类都漂移
  - 评估看 "negative flip"（旧模型对、新模型错）而不是只看整体 acc

用法
  python kd_finetune.py --data /path/to/data --ckpt old.pth --out new.pth
"""
import argparse, json, math
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import timm

# ---- 易混 pair / 组（类名 = 文件夹名）。也可以 3 类以上为一组 -------------
PAIRS = [
    ["hotate", "aburi_hotate"],
    ["maguro", "bincho"],
]


def build_model(num_classes, ckpt=None):
    m = timm.create_model("tf_efficientnet_lite1", num_classes=num_classes)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        m.load_state_dict(sd.get("state_dict", sd))
    return m


def build_transforms(size=240):
    # 尽量与原训练保持一致；对颜色敏感的 pair 不要用 hue jitter
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 无 hue/saturation
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),  # tf_efficientnet_lite 的归一化
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    return train_tf, eval_tf


def build_group_mask(class_to_idx, pairs, C):
    """group_mask[y] = 与 y 同组的所有类（含 y 自己）；非 pair 类全 False"""
    gm = torch.zeros(C, C, dtype=torch.bool)
    pair_ids = set()
    for g in pairs:
        ids = [class_to_idx[n] for n in g]
        pair_ids.update(ids)
        for i in ids:
            gm[i, ids] = True
    return gm, sorted(pair_ids)


def kd_loss(s, t, T, mask):
    """逐样本 KL(teacher || student)，mask=True 的 logit 不参与"""
    s = s.masked_fill(mask, -1e4)
    t = t.masked_fill(mask, -1e4)
    p_t = F.softmax(t / T, dim=1)
    log_p_s = F.log_softmax(s / T, dim=1)
    return F.kl_div(log_p_s, p_t, reduction="none").sum(1) * (T * T)


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()  # 用旧的 running mean/var，不更新
            # 如果想连 BN 的 affine 参数也冻结，打开下面两行
            # for p in m.parameters(): p.requires_grad_(False)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(preds), torch.cat(ys)


def compare(old_pred, new_pred, y, pair_ids, C):
    old_ok, new_ok = old_pred == y, new_pred == y
    is_pair = torch.isin(y, torch.tensor(pair_ids))
    neg = old_ok & ~new_ok  # 旧对新错
    pos = ~old_ok & new_ok  # 旧错新对
    per_cls_drop = {}
    for c in range(C):
        m = y == c
        d = int(neg[m].sum()) - int(pos[m].sum())
        if d > 0:
            per_cls_drop[c] = d
    return {
        "acc_old": old_ok.float().mean().item(),
        "acc_new": new_ok.float().mean().item(),
        "pair_acc_old": old_ok[is_pair].float().mean().item(),
        "pair_acc_new": new_ok[is_pair].float().mean().item(),
        "neg_flip_nonpair": int((neg & ~is_pair).sum()),
        "neg_flip_pair": int((neg & is_pair).sum()),
        "pos_flip_pair": int((pos & is_pair).sum()),
        "classes_with_net_drop": per_cls_drop,
    }


def passes_gate(r, max_neg_flip_nonpair, max_cls_drop):
    return (r["acc_new"] >= r["acc_old"]
            and r["pair_acc_new"] > r["pair_acc_old"]
            and r["neg_flip_nonpair"] <= max_neg_flip_nonpair
            and all(v <= max_cls_drop for v in r["classes_with_net_drop"].values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="kd_finetuned.pth")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4, help="backbone，约为原训练 lr 的 1/10~1/50")
    ap.add_argument("--head_lr_mult", type=float, default=10.0)
    ap.add_argument("--pair_boost", type=float, default=4.0, help="pair 类采样倍率")
    ap.add_argument("--alpha", type=float, default=1.0, help="KD 权重")
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--max_neg_flip_nonpair", type=int, default=3)
    ap.add_argument("--max_cls_drop", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train_tf, eval_tf = build_transforms()
    train_ds = datasets.ImageFolder(f"{args.data}/train", train_tf)
    val_ds = datasets.ImageFolder(f"{args.data}/val", eval_tf)
    C = len(train_ds.classes)
    group_mask, pair_ids = build_group_mask(train_ds.class_to_idx, PAIRS, C)

    # ---- 过采样 + logit adjustment ------------------------------------------
    targets = torch.tensor(train_ds.targets)
    counts = torch.bincount(targets, minlength=C).float()
    cls_w = torch.ones(C)
    cls_w[pair_ids] = args.pair_boost
    sampler = WeightedRandomSampler(cls_w[targets], num_samples=len(targets), replacement=True)
    # 采样后的类先验 ∝ counts * cls_w；训练时 logits + log(prior)，推理用原 logits
    log_prior = torch.log(counts * cls_w / (counts * cls_w).sum()).to(dev)

    train_dl = DataLoader(train_ds, args.bs, sampler=sampler, num_workers=args.workers,
                          pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, args.bs * 2, shuffle=False, num_workers=args.workers)

    teacher = build_model(C, args.ckpt).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = build_model(C, args.ckpt).to(dev)

    head = student.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    backbone_params = [p for p in student.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": head.parameters(), "lr": args.lr * args.head_lr_mult},
    ], weight_decay=1e-4)
    total = args.epochs * len(train_dl)
    warm = len(train_dl) // 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

    old_pred, y_val = predict(teacher, val_dl, dev)
    group_mask = group_mask.to(dev)
    best = None

    for ep in range(args.epochs):
        student.train()
        freeze_bn(student)
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.no_grad():
                t = teacher(x)  # 同一张增强图喂给 teacher
            s = student(x)
            ce = F.cross_entropy(s + log_prior, y)
            kd = kd_loss(s, t, args.T, group_mask[y]).mean()
            loss = ce + args.alpha * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        new_pred, _ = predict(student, val_dl, dev)
        r = compare(old_pred, new_pred, y_val, pair_ids, C)
        ok = passes_gate(r, args.max_neg_flip_nonpair, args.max_cls_drop)
        print(f"[ep {ep}] loss={loss.item():.4f} gate={'PASS' if ok else 'fail'} "
              + json.dumps({k: v for k, v in r.items() if k != 'classes_with_net_drop'}))
        if r["classes_with_net_drop"]:
            print("   net drop:", {train_ds.classes[c]: d for c, d in r["classes_with_net_drop"].items()})
        if ok and (best is None or r["pair_acc_new"] > best):
            best = r["pair_acc_new"]
            torch.save(student.state_dict(), args.out)
            print(f"   saved -> {args.out}")

    if best is None:
        print("没有 epoch 通过 gate：可尝试提高 alpha、降低 lr 或 pair_boost")


if __name__ == "__main__":
    main()
