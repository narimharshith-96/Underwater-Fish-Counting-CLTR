"""Turn a generic point-annotated crowd dataset into the exact format the OFFICIAL
CLTR code expects (see official/data/prepare_jhu.py, which this mirrors).

Why this file exists
---------------------
The official repo ships prepare scripts only for JHU-Crowd++ and NWPU-Crowd
(data/prepare_jhu.py, data/prepare_nwpu.py), because those are the two datasets the
paper's public release was trained/evaluated on. It has no script for ShanghaiTech /
UCF-QNRF / a custom dataset. This script fills that gap using the *same* on-disk
format, so the unmodified official dataset.py / image.py can load it without any
further changes:

    <root>/<split>/images_2048/NAME.jpg                 (resized image)
    <root>/<split>/gt_detr_map_2048/NAME.h5              (h5 with 'kpoint' (H,W) binary
                                                           head map and 'image' array)

(The "_2048" suffix matters: official/image.py does
 `img_path.replace('images', 'gt_detr_map')`, a substring replace. prepare_jhu.py
 names its output dirs 'images_2048'/'gt_detr_map_2048' so that replace still works
 -- 'images_2048' -> 'gt_detr_map_2048'. We keep the same convention for drop-in
 compatibility.)

Input layout expected (ShanghaiTech-style):
    <root>/<split>/images/IMG_1.jpg
    <root>/<split>/ground-truth/GT_IMG_1.mat     (ShanghaiTech .mat)   -- OR --
    <root>/<split>/points/IMG_1.txt              (one "x y" per line)

Usage:
    python prepare_generic.py --data_path /data/ShanghaiTech/part_A_final --splits train_data test_data
"""
import argparse
import glob
import os

import cv2
import h5py
import numpy as np
from PIL import Image
from scipy.io import loadmat


def load_points(img_path):
    root = os.path.dirname(os.path.dirname(img_path))
    stem = os.path.splitext(os.path.basename(img_path))[0]
    mat_candidates = [
        os.path.join(root, "ground-truth", f"GT_{stem}.mat"),
        os.path.join(root, "ground_truth", f"GT_{stem}.mat"),   # some ShanghaiTech mirrors use an underscore
    ]
    txt = os.path.join(root, "points", f"{stem}.txt")
    mat = next((m for m in mat_candidates if os.path.exists(m)), None)
    if mat:
        pts = loadmat(mat)["image_info"][0, 0][0, 0][0]
    elif os.path.exists(txt):
        pts = np.loadtxt(txt, ndmin=2) if os.path.getsize(txt) > 0 else np.zeros((0, 2))
    else:
        raise FileNotFoundError(f"no annotation for {img_path} (looked for {mat_candidates} and {txt})")
    return np.asarray(pts, np.float32).reshape(-1, 2)[:, :2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--splits", nargs="+", default=["train_data", "test_data"])
    ap.add_argument("--max_size", type=int, default=2048, help="cap the longer side (as in prepare_jhu.py)")
    ap.add_argument("--min_size", type=int, default=512, help="floor the shorter side (as in prepare_jhu.py)")
    args = ap.parse_args()

    for split in args.splits:
        src = os.path.join(args.data_path, split, "images")
        img_dir = src.replace("images", "images_2048")
        gt_dir = src.replace("images", "gt_detr_map_2048")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(gt_dir, exist_ok=True)

        paths = sorted(sum([glob.glob(os.path.join(src, e)) for e in ("*.jpg", "*.jpeg", "*.png")], []))
        assert paths, f"no images found in {src}"
        for p in paths:
            img = cv2.imread(p)
            pil = Image.open(p).convert("RGB")
            pts = load_points(p)

            # same two-stage resize as official/data/prepare_jhu.py: cap the long side,
            # then floor the short side, so very small/large images behave consistently.
            h, w = img.shape[:2]
            r1 = args.max_size / max(h, w) if max(h, w) >= args.max_size else 1.0
            h2, w2 = h * r1, w * r1
            r2 = args.min_size / min(h2, w2) if min(h2, w2) <= args.min_size else 1.0
            rate = r1 * r2

            img = cv2.resize(img, (0, 0), fx=rate, fy=rate, interpolation=cv2.INTER_CUBIC)
            pil = pil.resize((img.shape[1], img.shape[0]), Image.BICUBIC)
            pts = pts * rate

            kpoint = np.zeros((img.shape[0], img.shape[1]), np.uint8)
            for x, y in pts:
                xi, yi = int(round(x)), int(round(y))
                if 0 <= yi < kpoint.shape[0] and 0 <= xi < kpoint.shape[1]:
                    kpoint[yi, xi] = 1  # official convention: kpoint[row, col] = kpoint[y, x]

            stem = os.path.basename(p)
            cv2.imwrite(os.path.join(img_dir, stem), img)
            with h5py.File(os.path.join(gt_dir, os.path.splitext(stem)[0] + ".h5"), "w") as hf:
                hf["kpoint"] = kpoint
                hf["image"] = np.asarray(pil)
        print(f"{split}: wrote {len(paths)} images -> {img_dir} / {gt_dir}")


if __name__ == "__main__":
    main()
