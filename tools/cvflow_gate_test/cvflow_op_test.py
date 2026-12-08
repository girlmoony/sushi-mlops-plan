"""
CVflow 转换可行性测试：pair 专家的"模型内判断"只用基础算子能否转成 bin
=====================================================================
目的：在动真实模型之前，先确认 gating 用到的算子 CVflow 都支持。
本脚本造一个很小的测试模型（小 CNN + 400 类 head + pair 专家 head + gating），
导出 ONNX，用 onnxruntime 对比 PyTorch 结果，并列出图里用到的全部算子。
把导出的 .onnx 交给 CVflow 工具链实际转一次即可。

gating 的写法（不用 TopK / Where / Gather / if）：
  - 取固定类的概率：  p_pair = p @ S        S 是常量 one-hot 矩阵 [400, 2K]  → MatMul
  - "top-2 是这一对"：改写成 p_a + p_b > tau_mass（这一对占了绝大部分概率）
  - "主模型拿不准"：  (p_a - p_b)^2 < tau_margin^2                         → 不需要 Abs
  - "专家有把握"：    (q_a - q_b)^2 > (2*tau_conf - 1)^2
  - 条件 → 0/1 掩码：
        variant=cmp  : Less/Greater + Cast           （标准写法）
        variant=clip : Clip((x)*K, 0, 1) 的硬阈值近似   （只用 Sub/Mul/Clip，兼容性最高）
  - 写回：out = p + ((p_a+p_b)*q - p_pair) * mask @ S^T
          只改这一对的两个概率，且两者之和不变 → 其他 398 类完全不变，输出仍是合法分布

用法
  python cvflow_op_test.py --variant cmp  --out gate_cmp.onnx
  python cvflow_op_test.py --variant clip --out gate_clip.onnx
两个都转一下，看哪个能过 CVflow。
"""
import argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

C = 400
PAIR_IDX = [(10, 11), (20, 21), (30, 31)]  # 测试用的固定类编号；实际换成 14 对的编号
K_SHARP = 1000.0                            # clip 版的陡峭度


class GatedHead(nn.Module):
    """接在 backbone 特征之后：主 head + pair 专家 head + 模型内判断。输出 400 类概率"""

    def __init__(self, feat_dim, pairs, tau_mass=0.9, tau_margin=0.3, tau_conf=0.7, variant="cmp"):
        super().__init__()
        self.main_fc = nn.Linear(feat_dim, C)
        self.expert_fc = nn.Linear(feat_dim, 2 * len(pairs))  # 每对 2 个 logit：[a, b]
        S = torch.zeros(C, 2 * len(pairs))
        for k, (a, b) in enumerate(pairs):
            S[a, 2 * k], S[b, 2 * k + 1] = 1, 1
        P = torch.zeros(2 * len(pairs), len(pairs))  # 把 [a,b] 两列合并成一列（求和）
        for k in range(len(pairs)):
            P[2 * k, k] = P[2 * k + 1, k] = 1
        D = torch.zeros(2 * len(pairs), len(pairs))  # a - b
        for k in range(len(pairs)):
            D[2 * k, k], D[2 * k + 1, k] = 1, -1
        self.register_buffer("S", S)
        self.register_buffer("P", P)
        self.register_buffer("D", D)
        B = torch.zeros(2 * len(pairs))
        B[1::2] = 1                                  # 第 2k+1 列 = 1 - q_a
        self.register_buffer("B", B)
        self.tau_mass, self.tau_m2 = tau_mass, tau_margin ** 2
        self.tau_c2 = (2 * tau_conf - 1) ** 2
        self.variant = variant

    def _gt(self, x, t):  # x > t → 1，否则 0
        if self.variant == "cmp":
            return (x > t).float()
        return torch.clamp((x - t) * K_SHARP, 0, 1)

    def forward(self, f):
        p = F.softmax(self.main_fc(f), dim=1)                    # [N,400]
        pp = p @ self.S                                           # [N,2K]  每对 (p_a, p_b)
        mass = pp @ self.P                                        # [N,K]   p_a + p_b
        diff = pp @ self.D                                        # [N,K]   p_a - p_b

        e = self.expert_fc(f)                                     # [N,2K]
        # 每对内做 2 类 softmax：q_b = sigmoid(e_b - e_a)
        ed = e @ self.D                                           # e_a - e_b
        q_a = torch.sigmoid(ed)
        q = q_a @ self.D.t() + self.B                             # [N,2K]  (q_a, 1-q_a)，只用 MatMul/Add
        qd = q @ self.D                                           # q_a - q_b

        m = (self._gt(mass, self.tau_mass)                        # 这一对是 top-2
             * self._gt(self.tau_m2 - diff * diff, 0.0)           # 主模型拿不准
             * self._gt(qd * qd - self.tau_c2, 0.0))              # 专家有把握
        m2 = m @ self.P.t()                                       # [N,2K] 掩码展开到 a,b 两列

        mass2 = mass @ self.P.t()                                 # [N,2K]
        delta = (mass2 * q - pp) * m2                             # 只在触发时改，和不变
        return p + delta @ self.S.t()                             # [N,400]


class TinyNet(nn.Module):
    """代替 EfficientNet-Lite1 backbone 的小网络，只为测试 head 部分的算子"""

    def __init__(self, variant, feat_dim=64):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU6(), nn.Conv2d(16, feat_dim, 3, 2, 1), nn.ReLU6(),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = GatedHead(feat_dim, PAIR_IDX, variant=variant)

    def forward(self, x):
        return self.head(self.body(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["cmp", "clip"], default="cmp")
    ap.add_argument("--out", default="gate_test.onnx")
    ap.add_argument("--opset", type=int, default=11)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    torch.manual_seed(0)

    m = TinyNet(args.variant).eval()
    # 人为制造会触发 gating 的情况：让主 head 偏向 pair (10,11) 且两者接近，专家明确偏向 11
    with torch.no_grad():
        m.head.main_fc.bias.zero_(); m.head.main_fc.bias[10] = 8; m.head.main_fc.bias[11] = 7.9
        m.head.main_fc.weight.mul_(0.01)
        m.head.expert_fc.bias.zero_(); m.head.expert_fc.bias[1] = 3

    x = torch.randn(2, 3, args.size, args.size)
    with torch.no_grad():
        y = m(x)
        p_main = F.softmax(m.head.main_fc(m.body(x)), 1)
    print(f"main top1={p_main.argmax(1).tolist()}  gated top1={y.argmax(1).tolist()}  "
          f"sum={y.sum(1).tolist()}  others_changed={(y - p_main)[:, 12:].abs().max().item():.2e}")

    torch.onnx.export(m, x, args.out, opset_version=args.opset, input_names=["input"], output_names=["prob"],
                      dynamo=False)
    import onnx, onnxruntime as ort
    g = onnx.load(args.out)
    onnx.checker.check_model(g)
    ops = sorted({n.op_type for n in g.graph.node})
    print("ONNX ops:", ops)
    out = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    print(f"onnxruntime vs torch max diff: {np.abs(out - y.numpy()).max():.2e}  -> {args.out}")


if __name__ == "__main__":
    main()
