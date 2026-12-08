#!/usr/bin/env python3
"""
jpg_to_yuv.py
JPG 画像を、モデル入力用の RAW YUV（NV12 / NV21 / I420）に、なるべく劣化させずに変換するツール。

方針（3 つのポイント）:
  1) RGB を経由しない
     JPG は内部で YCbCr（BT.601・full range）として保存されている。
     PIL の draft モードで、デコーダから YCbCr のまま取り出す（RGB への変換・丸めをしない）。
  2) 色範囲と色規格をカメラに合わせる
     カメラの YUV が limited range（16〜235）や BT.709 の場合、浮動小数点のまま変換し、最後に 1 回だけ丸める。
  3) UV（色差）を半分の解像度にするときは 2x2 平均
     間引き（1 画素おき）ではなく、4 画素の平均を取る。

使い方:
  # 1 枚を変換（既定: NV12, limited range, BT.601）
  python jpg_to_yuv.py convert --input a.jpg --output-dir out/

  # フォルダ内の JPG をまとめて変換し、確認用 PNG も出力
  python jpg_to_yuv.py convert --input jpg_dir/ --output-dir out/ --format nv12 --range limited --matrix bt601 --preview

  # カメラの RAW YUV フレームから、色範囲（limited / full）を推定する
  python jpg_to_yuv.py check-range --input cam_frames/ --width 1920 --height 1080

注意:
  - JPG 圧縮で失われた情報は戻らない。このツールは「これ以上劣化させない」ためのもの。
  - --range / --matrix は、モデルの学習に使ったカメラ YUV と同じ設定にすること。
    分からない場合は check-range でカメラ側を確認する。

必要なもの: pip install pillow numpy （--preview の確認には opencv-python も使う）
"""

import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

JPG_EXTS = (".jpg", ".jpeg", ".JPG", ".JPEG")

# 輝度係数 (Kr, Kb)
KR_KB = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722)}


# ---------------------------------------------------------------- 読み込み（RGB を経由しない）
def load_jpeg_ycbcr(path):
    """JPG を YCbCr（BT.601 full range）の float32 配列 (H, W, 3) として読み込む。"""
    im = Image.open(path)
    used_draft = False
    if im.format == "JPEG" and im.mode in ("RGB", "YCbCr"):
        # draft で YCbCr を指定すると、libjpeg の色変換（YCbCr→RGB）が行われない。
        # サイズは元のまま（縮小デコードしない）。
        im.draft("YCbCr", im.size)
        used_draft = im.mode == "YCbCr"
    if im.size != Image.open(path).size:
        sys.exit(f"想定外: デコードサイズが変わりました: {path}")
    if im.mode == "L":  # グレースケール JPG
        y = np.asarray(im, dtype=np.float32)
        return np.dstack([y, np.full_like(y, 128), np.full_like(y, 128)]), True
    if im.mode != "YCbCr":
        im = im.convert("RGB").convert("YCbCr")  # CMYK などの例外的なケース
    return np.asarray(im, dtype=np.float32), used_draft


# ---------------------------------------------------------------- 色規格・色範囲の変換（float のまま）
def convert_color(ycc, matrix, rng):
    """入力: BT.601 full range の YCbCr (float)。出力: 指定 matrix / range の YCbCr (float, 丸め前)。"""
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0

    if matrix != "bt601":
        # 601 full → RGB (float, クリップなし) → 709
        kr, kb = KR_KB["bt601"]
        r = y + 2 * (1 - kr) * cr
        b = y + 2 * (1 - kb) * cb
        g = (y - kr * r - kb * b) / (1 - kr - kb)
        kr, kb = KR_KB[matrix]
        y = kr * r + (1 - kr - kb) * g + kb * b
        cb = (b - y) / (2 * (1 - kb))
        cr = (r - y) / (2 * (1 - kr))

    if rng == "limited":
        y = 16.0 + y * (219.0 / 255.0)
        cb = cb * (224.0 / 255.0)
        cr = cr * (224.0 / 255.0)
    return y, cb + 128.0, cr + 128.0


def downsample_2x2(c):
    """2x2 平均で縦横半分にする（奇数サイズは端を複製して偶数にする）。"""
    h, w = c.shape
    if h % 2 or w % 2:
        c = np.pad(c, ((0, h % 2), (0, w % 2)), mode="edge")
        h, w = c.shape
    return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def to_u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def pack(y, u, v, fmt):
    """Y (H,W), U/V (H/2,W/2) を指定フォーマットのバイト列にする。"""
    if fmt == "i420":
        return np.concatenate([y.ravel(), u.ravel(), v.ravel()])
    uv = np.empty((u.shape[0], u.shape[1] * 2), dtype=np.uint8)
    if fmt == "nv12":
        uv[:, 0::2], uv[:, 1::2] = u, v
    else:  # nv21
        uv[:, 0::2], uv[:, 1::2] = v, u
    return np.concatenate([y.ravel(), uv.ravel()])


# ---------------------------------------------------------------- 確認用: YUV → BGR（自前の逆変換）
def yuv_to_bgr_preview(y, u, v, matrix, rng):
    y = y.astype(np.float32)
    u = np.repeat(np.repeat(u.astype(np.float32), 2, 0), 2, 1)[: y.shape[0], : y.shape[1]] - 128.0
    v = np.repeat(np.repeat(v.astype(np.float32), 2, 0), 2, 1)[: y.shape[0], : y.shape[1]] - 128.0
    if rng == "limited":
        y = (y - 16.0) * (255.0 / 219.0)
        u = u * (255.0 / 224.0)
        v = v * (255.0 / 224.0)
    kr, kb = KR_KB[matrix]
    r = y + 2 * (1 - kr) * v
    b = y + 2 * (1 - kb) * u
    g = (y - kr * r - kb * b) / (1 - kr - kb)
    return to_u8(np.dstack([b, g, r]))


# ---------------------------------------------------------------- convert
def list_inputs(path, exts):
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.endswith(exts))
        if not files:
            sys.exit(f"対象ファイルがありません: {path}")
        return files
    return [path]


def run_convert(args):
    os.makedirs(args.output_dir, exist_ok=True)
    files = list_inputs(args.input, JPG_EXTS)
    print(f"設定: format={args.format}  range={args.range}  matrix={args.matrix}  ({len(files)} 枚)")
    for path in files:
        ycc, direct = load_jpeg_ycbcr(path)
        h, w = ycc.shape[:2]
        yf, uf, vf = convert_color(ycc, args.matrix, args.range)
        y = to_u8(yf)
        u = to_u8(downsample_2x2(uf))
        v = to_u8(downsample_2x2(vf))
        if h % 2 or w % 2:
            print(f"  [注意] {os.path.basename(path)} のサイズ {w}x{h} が奇数です。UV は端を複製して計算しました。")

        stem = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(args.output_dir, f"{stem}_{w}x{h}_{args.format}.yuv")
        pack(y, u, v, args.format).tofile(out)
        note = "YCbCr を直接取得" if direct else "RGB 経由（draft 不可）"
        print(f"  {os.path.basename(path)} → {os.path.basename(out)}  [{note}]  Y: {y.min()}〜{y.max()}")

        if args.preview:
            import cv2
            prev = yuv_to_bgr_preview(y, u, v, args.matrix, args.range)
            cv2.imwrite(os.path.join(args.output_dir, f"{stem}_preview.png"), prev)
            # 元の JPG（通常のデコード）との差
            ref = cv2.imread(path)
            if ref is not None and ref.shape == prev.shape:
                mse = np.mean((ref.astype(np.float32) - prev.astype(np.float32)) ** 2)
                psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else float("inf")
                print(f"      確認: 元 JPG との PSNR = {psnr:.1f} dB（UV 半減の影響を含む。40dB 以上なら良好）")


# ---------------------------------------------------------------- check-range
def run_check_range(args):
    files = list_inputs(args.input, (".yuv", ".raw", ".nv12", ".nv21", ".i420", ".bin"))
    n = args.width * args.height
    ys = []
    for f in files:
        d = np.fromfile(f, dtype=np.uint8)
        if d.size < n:
            print(f"  スキップ（サイズ不足）: {f}")
            continue
        ys.append(d[:n])
    if not ys:
        sys.exit("読み込めるフレームがありません")
    y = np.concatenate(ys)
    lo, hi = int(y.min()), int(y.max())
    p = np.percentile(y, [0.1, 99.9])
    below, above = np.mean(y < 16) * 100, np.mean(y > 235) * 100
    print(f"フレーム数: {len(ys)}")
    print(f"Y の最小/最大: {lo} / {hi}   (0.1% 点: {p[0]:.0f}, 99.9% 点: {p[1]:.0f})")
    print(f"Y < 16 の画素: {below:.3f}%   Y > 235 の画素: {above:.3f}%")
    if below < 0.01 and above < 0.01:
        print("→ limited range（16〜235）の可能性が高い。--range limited を使う。")
    elif below > 0.1 or above > 0.1:
        print("→ full range（0〜255）の可能性が高い。--range full を使う。")
    else:
        print("→ 判定が難しい。暗い場所と明るい場所（白い皿など）を含むフレームを増やして再確認する。")
    print("※ BT.601 / BT.709 は画素値からは判定できません。カメラ・SDK の資料か ffprobe の color_space で確認してください。")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="JPG → RAW YUV 変換（低劣化）")
    sub = p.add_subparsers(dest="mode", required=True)

    c = sub.add_parser("convert", help="JPG を YUV に変換")
    c.add_argument("--input", required=True, help="JPG ファイルまたはフォルダ")
    c.add_argument("--output-dir", required=True)
    c.add_argument("--format", default="nv12", choices=["nv12", "nv21", "i420"])
    c.add_argument("--range", default="limited", choices=["limited", "full"],
                   help="カメラ YUV の色範囲（既定 limited）")
    c.add_argument("--matrix", default="bt601", choices=["bt601", "bt709"],
                   help="カメラ YUV の色規格（既定 bt601）")
    c.add_argument("--preview", action="store_true", help="確認用 PNG を出力し、元 JPG との差を表示")

    k = sub.add_parser("check-range", help="カメラの RAW YUV から色範囲を推定")
    k.add_argument("--input", required=True, help="RAW YUV ファイルまたはフォルダ")
    k.add_argument("--width", type=int, required=True)
    k.add_argument("--height", type=int, required=True)

    args = p.parse_args()
    {"convert": run_convert, "check-range": run_check_range}[args.mode](args)


if __name__ == "__main__":
    main()
