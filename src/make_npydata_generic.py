"""Create .npy image-path lists for IOCfish5K prepared splits."""
import argparse
import os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data_path", required=True, help="prepared IOCfish5K root")
ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
ap.add_argument("--name", default="iocfish5k")
ap.add_argument("--out_dir", default="./npydata")
args = ap.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
for split in args.splits:
    img_dir = os.path.join(args.data_path, split, "images_2048")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Missing prepared split: {img_dir}")
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not files:
        raise RuntimeError(f"No images found in {img_dir}")
    paths = [os.path.join(img_dir, f) for f in files]
    out = os.path.join(args.out_dir, f"{args.name}_{split}.npy")
    np.save(out, np.asarray(paths))
    print(f"{split}: {len(paths)} images -> {out}")
