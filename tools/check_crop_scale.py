#!/usr/bin/env python3
"""
check_crop_scale.py
皿の切り出し画像（256x256 など）が、原画像から「縮小」されたのか「拡大」されたのかを判定するツール。

使い方（3 モード）:

  1) 原画像（1920x1080 のフレーム）だけを渡す  ← 一番確実
     皿をハフ円変換で自動検出し、直径[px] と、切り出し→256 にしたときの倍率を出す。
       python check_crop_scale.py frame --image frame.png
       python check_crop_scale.py frame --image frame.yuv --width 1920 --height 1080 --yuv-format nv12
       python check_crop_scale.py frame --image frame.png --margin 1.2 --debug out.png
     検出がうまくいかない場合は、検出枠を直接指定できる:
       python check_crop_scale.py frame --image frame.png --bbox 820,400,480,480

  2) 原画像と、そこから作った切り出し画像を両方渡す
     両方で皿の直径を測り、その比から実際の倍率を出す（切り出しの余白比を知らなくてよい）。
       python check_crop_scale.py pair --image frame.png --crop crop_256.png

  3) 切り出し画像だけを渡す（参考程度）
     拡大されたかどうかの「兆候」だけを調べる。縮小された倍率は画像 1 枚からは分からない。
       python check_crop_scale.py crop --crop crop_256.png

判定:
  倍率 = 出力サイズ / 原画像上の切り出し枠サイズ
  倍率 < 1 → 縮小（細かいテクスチャが失われる）
  倍率 > 1 → 拡大（情報は増えも減りもしない）
  倍率 ≒ 1 → ほぼ等倍

必要なもの: pip install opencv-python numpy
"""

import argparse
import os
import sys

import cv2
import numpy as np

RAW_EXTS = {".yuv", ".raw", ".nv12", ".nv21", ".i420", ".bin"}


# ---------------------------------------------------------------- 読み込み
def load_gray(path, width=None, height=None, yuv_format="nv12"):
    """画像をグレースケール(輝度)で読み込む。RAW YUV の場合は Y プレーンをそのまま使う。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTS:
        if not (width and height):
            sys.exit("RAW/YUV ファイルには --width と --height が必要です")
        data = np.fromfile(path, dtype=np.uint8)
        y_size = width * height
        expected = y_size * 3 // 2  # nv12 / nv21 / i420 はいずれも 1.5 bytes/pixel
        if data.size < y_size:
            sys.exit(f"ファイルサイズが足りません: {data.size} bytes (Y だけで {y_size} bytes 必要)")
        if data.size != expected:
            print(f"[注意] ファイルサイズ {data.size} bytes が {yuv_format} の想定 {expected} bytes と一致しません。"
                  " 先頭の Y プレーンだけを使います。")
        return data[:y_size].reshape(height, width)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"画像を読み込めません: {path}")
    if img.dtype != np.uint8:  # 16bit PNG など
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    return img


# ---------------------------------------------------------------- 皿の検出
def detect_plates(gray, min_frac=0.08, max_frac=0.9, max_plates=5):
    """ハフ円変換で皿（円）を検出する。戻り値: [(cx, cy, r), ...]（原画像座標、強い順）
    min_frac / max_frac: 皿直径の最小/最大を、画像の短辺に対する比率で指定。
    """
    h, w = gray.shape
    short = min(h, w)
    # 速度のため、短辺が 540px 程度になるよう縮小して検出
    s = min(1.0, 540.0 / short)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    small = cv2.medianBlur(small, 5)
    ss = min(small.shape)
    min_r = max(5, int(ss * min_frac / 2))
    max_r = int(ss * max_frac / 2)

    circles = None
    # しきい値を緩めながら数回試す
    for param2 in (60, 45, 35, 25):
        circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_r * 2,
                                   param1=100, param2=param2, minRadius=min_r, maxRadius=max_r)
        if circles is not None:
            break
    if circles is None:
        return []
    out = []
    for cx, cy, r in circles[0][:max_plates]:
        out.append((cx / s, cy / s, r / s))
    return out


def scale_verdict(scale):
    if scale < 0.95:
        return f"縮小（約 {scale:.2f} 倍）→ 細かいテクスチャが失われている可能性あり"
    if scale > 1.05:
        return f"拡大（約 {scale:.2f} 倍）→ 情報は増えないが失われてもいない"
    return f"ほぼ等倍（約 {scale:.2f} 倍）"


# ---------------------------------------------------------------- モード 1: frame
def run_frame(args):
    gray = load_gray(args.image, args.width, args.height, args.yuv_format)
    h, w = gray.shape
    print(f"原画像: {w}x{h}")

    if args.bbox:
        x, y, bw, bh = [int(v) for v in args.bbox.split(",")]
        side = max(bw, bh)
        print(f"指定された検出枠: x={x} y={y} w={bw} h={bh}  → 切り出し枠 {side}px")
        print(f"出力 {args.out_size}px への倍率: {scale_verdict(args.out_size / side)}")
        return

    plates = detect_plates(gray, args.min_frac, args.max_frac)
    if not plates:
        print("皿を検出できませんでした。--min-frac / --max-frac を調整するか、--bbox で検出枠を指定してください。")
        return

    print(f"検出された皿: {len(plates)} 枚（余白比 margin={args.margin} として計算）")
    for i, (cx, cy, r) in enumerate(plates, 1):
        d = 2 * r
        crop = d * args.margin
        scale = args.out_size / crop
        line = f"  #{i}: 中心=({cx:.0f},{cy:.0f}) 直径={d:.0f}px  切り出し枠≈{crop:.0f}px  → {scale_verdict(scale)}"
        if args.plate_cm:
            line += f"  / 原画像 {d / args.plate_cm:.1f} px/cm, 出力 {args.out_size / (crop / d * args.plate_cm):.1f} px/cm"
        print(line)

    if args.debug:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for i, (cx, cy, r) in enumerate(plates, 1):
            cv2.circle(vis, (int(cx), int(cy)), int(r), (0, 0, 255), 3)
            half = int(r * args.margin)
            cv2.rectangle(vis, (int(cx) - half, int(cy) - half), (int(cx) + half, int(cy) + half), (0, 255, 0), 2)
            cv2.putText(vis, f"#{i} d={2 * r:.0f}px", (int(cx - r), int(cy - r) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imwrite(args.debug, vis)
        print(f"検出結果を保存しました: {args.debug}（赤=皿、緑=切り出し枠の目安）")


# ---------------------------------------------------------------- モード 2: pair
def run_pair(args):
    frame = load_gray(args.image, args.width, args.height, args.yuv_format)
    crop = load_gray(args.crop)
    fp = detect_plates(frame, args.min_frac, args.max_frac)
    # 切り出し画像の中では皿は大きく写っているはず
    cp = detect_plates(crop, 0.4, 1.0, max_plates=1)
    if not fp or not cp:
        print("どちらかの画像で皿を検出できませんでした。frame モードで --bbox を使ってください。")
        return
    cx0, cy0 = crop.shape[1] / 2, crop.shape[0] / 2
    d_crop = 2 * cp[0][2]
    # 原画像に複数皿がある場合は、直径が最も近いものではなく「一番強い検出」を使い、候補も表示
    print(f"切り出し画像: {crop.shape[1]}x{crop.shape[0]}  皿直径 {d_crop:.0f}px")
    for i, (cx, cy, r) in enumerate(fp, 1):
        d = 2 * r
        print(f"  原画像の皿 #{i}: 直径 {d:.0f}px → 倍率 {scale_verdict(d_crop / d)}")
    if len(fp) > 1:
        print("  ※ 原画像に複数の皿があります。切り出し元の皿の行を見てください。")
    if abs(cp[0][0] - cx0) > crop.shape[1] * 0.15 or abs(cp[0][1] - cy0) > crop.shape[0] * 0.15:
        print("  ※ 切り出し画像内で検出した円が中心から外れています。誤検出の可能性があります。")


# ---------------------------------------------------------------- モード 3: crop
def run_crop(args):
    """拡大の兆候を調べる。
    拡大された画像は、いったん f 倍縮小して戻しても、元の拡大率 f までならほとんど変化しない。
    その誤差が急に増える点から、おおよその拡大率を推定する。
    """
    g = load_gray(args.crop).astype(np.float32)
    h, w = g.shape
    print(f"切り出し画像: {w}x{h}")
    factors = [1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    errs = []
    for f in factors:
        sw, sh = max(8, int(round(w / f))), max(8, int(round(h / f)))
        down = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
        up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
        errs.append(float(np.sqrt(np.mean((g - up) ** 2))))
    # 縮小しない場合の基準（1.1 倍）との比
    base = errs[0] + 1e-6
    print("  縮小→再拡大したときの誤差（RMSE）:")
    for f, e in zip(factors, errs):
        print(f"    1/{f:<4} → {e:6.2f}  （1.1 倍のときの {e / base:4.1f} 倍）")

    # 高周波エネルギーの割合（拡大画像は高周波がほとんどない）
    spec = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
    yy, xx = np.mgrid[-h // 2:h - h // 2, -w // 2:w - w // 2]
    rad = np.sqrt((xx / (w / 2)) ** 2 + (yy / (h / 2)) ** 2)
    hf = spec[rad > 0.5].sum() / (spec.sum() + 1e-6)
    print(f"  高周波成分の割合（ナイキストの半分以上）: {hf * 100:.1f}%")

    est = None
    for f, e in zip(factors[1:], errs[1:]):
        if e > base * 2.0:
            break
        est = f
    if errs[0] < 1.0 and est:
        print(f"→ 拡大された可能性が高い（おおよそ {est} 倍以上の拡大）。")
    elif hf < 0.03:
        print("→ 高周波が少なく、拡大またはボケた画像の可能性あり。")
    else:
        print("→ 拡大の兆候はなし（等倍または縮小）。縮小の倍率はこの画像 1 枚からは判定できません。"
              " frame モードか pair モードを使ってください。")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="切り出し画像が縮小/拡大されたかを判定する")
    sub = p.add_subparsers(dest="mode", required=True)

    def common_frame(sp):
        sp.add_argument("--image", required=True, help="原画像 (png/jpg/bmp または RAW YUV)")
        sp.add_argument("--width", type=int, help="RAW YUV の幅")
        sp.add_argument("--height", type=int, help="RAW YUV の高さ")
        sp.add_argument("--yuv-format", default="nv12", choices=["nv12", "nv21", "i420"])
        sp.add_argument("--min-frac", type=float, default=0.08, help="皿直径の最小（短辺比）")
        sp.add_argument("--max-frac", type=float, default=0.9, help="皿直径の最大（短辺比）")

    f = sub.add_parser("frame", help="原画像から皿を検出して倍率を計算")
    common_frame(f)
    f.add_argument("--margin", type=float, default=1.2, help="切り出し枠 = 皿直径 x margin（既定 1.2）")
    f.add_argument("--out-size", type=int, default=256, help="保存サイズ（既定 256）")
    f.add_argument("--bbox", help="検出枠を直接指定 x,y,w,h（自動検出の代わり）")
    f.add_argument("--plate-cm", type=float, help="皿の実寸直径[cm]（指定すると px/cm も表示）")
    f.add_argument("--debug", help="検出結果を描いた画像の保存先")

    pr = sub.add_parser("pair", help="原画像と切り出し画像の皿直径から倍率を計算")
    common_frame(pr)
    pr.add_argument("--crop", required=True, help="切り出し画像 (256x256 など)")

    c = sub.add_parser("crop", help="切り出し画像だけで拡大の兆候を調べる（参考）")
    c.add_argument("--crop", required=True)

    args = p.parse_args()
    {"frame": run_frame, "pair": run_pair, "crop": run_crop}[args.mode](args)


if __name__ == "__main__":
    main()
