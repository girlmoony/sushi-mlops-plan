"""
验证"特征已够用，只需改最后一层"的假设，并直接得到 pair 专用的判别 head
-----------------------------------------------------------------------------
1. 冻结 backbone，提取 penultimate 特征（GAP 后的 1280 维）
2. 每个 pair 用 L2 正则的 Logistic Regression 训练二分类器（linear probe）
3. 在 val 上比较：主模型在 pair 内的 acc vs probe 的 acc
   - probe 明显更高 → 特征里已有区分信息，只是 FC 没学好 → 只改 head 即可
   - probe 也不高   → 信息在 GAP/低分辨率阶段已经丢失 → 需要微调 backbone / 提高分辨率
4. 推理时做 gating：只有当 top-2 恰好是某个 pair 时，才用 probe 重新决定这两类的顺序
   → 其他类的预测在结构上不受影响

用法: python pair_probe.py --data /path/to/data --ckpt old.pth
"""
import argparse, pickle
import numpy as np, torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import timm

PAIRS = [("hotate", "aburi_hotate"), ("maguro", "bincho")]


def build_model(C, ckpt):
    m = timm.create_model("tf_efficientnet_lite1", num_classes=C)
    sd = torch.load(ckpt, map_location="cpu")
    m.load_state_dict(sd.get("state_dict", sd))
    return m.eval()


@torch.no_grad()
def extract(model, ds, dev, bs=128):
    feats, logits, ys = [], [], []
    for x, y in DataLoader(ds, bs, shuffle=False, num_workers=4):
        f = model.forward_head(model.forward_features(x.to(dev)), pre_logits=True)
        feats.append(f.cpu()); logits.append(model.get_classifier()(f).cpu()); ys.append(y)
    return torch.cat(feats).numpy(), torch.cat(logits), torch.cat(ys).numpy()


def apply_gating(logits, feats, probes):
    """logits: [N,C] torch, feats: [N,D] numpy, probes: {(a,b): clf}；返回新的 top1"""
    top2 = logits.topk(2, dim=1).indices.numpy()
    pred = top2[:, 0].copy()
    for (a, b), clf in probes.items():
        hit = ((top2[:, 0] == a) & (top2[:, 1] == b)) | ((top2[:, 0] == b) & (top2[:, 1] == a))
        if hit.any():
            p_b = clf.predict_proba(feats[hit])[:, 1]  # label 1 = b
            pred[hit] = np.where(p_b > 0.5, b, a)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", type=int, default=240)
    ap.add_argument("--out", default="pair_probes.pkl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tf = transforms.Compose([transforms.Resize(int(args.size * 1.14)), transforms.CenterCrop(args.size),
                             transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    tr = datasets.ImageFolder(f"{args.data}/train", tf)
    va = datasets.ImageFolder(f"{args.data}/val", tf)
    c2i = tr.class_to_idx
    model = build_model(len(tr.classes), args.ckpt).to(dev)

    Ftr, _, ytr = extract(model, tr, dev)
    Fva, Lva, yva = extract(model, va, dev)

    probes = {}
    for na, nb in PAIRS:
        a, b = c2i[na], c2i[nb]
        mtr, mva = np.isin(ytr, [a, b]), np.isin(yva, [a, b])
        clf = make_pipeline(StandardScaler(),
                            LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=5, max_iter=5000))
        clf.fit(Ftr[mtr], (ytr[mtr] == b).astype(int))
        probes[(a, b)] = clf

        # 主模型在 pair 内的二选一能力：只比较 a、b 两个 logit
        main_bin = np.where(Lva[mva][:, b] > Lva[mva][:, a], b, a)
        probe_bin = np.where(clf.predict(Fva[mva]) == 1, b, a)
        print(f"{na} vs {nb}: n_val={mva.sum()}  main(a/b logit)={np.mean(main_bin == yva[mva]):.3f}"
              f"  probe={np.mean(probe_bin == yva[mva]):.3f}")

    base = Lva.argmax(1).numpy()
    gated = apply_gating(Lva, Fva, probes)
    print(f"overall val top1: base={np.mean(base == yva):.4f}  gated={np.mean(gated == yva):.4f}  "
          f"neg_flips={int(((base == yva) & (gated != yva)).sum())}  "
          f"pos_flips={int(((base != yva) & (gated == yva)).sum())}")
    with open(args.out, "wb") as f:
        pickle.dump(probes, f)


if __name__ == "__main__":
    main()
