"""Prepare IOCfish5K for the patched CLTR pipeline.

Accepts split-list entries with or without image extensions (e.g. 0236 or
0236.jpg). Missing XML annotations are treated as an error by default so that
images are never silently assigned zero fish.
"""
import argparse
import os
import xml.etree.ElementTree as ET

import cv2
import h5py
import numpy as np

SPLIT_FILES = {"train": "train_id.txt", "val": "val_id.txt", "test": "test_id.txt"}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def normalise_id(value):
    value = value.strip()
    stem, ext = os.path.splitext(value)
    return stem if ext.lower() in (".jpg", ".jpeg", ".png", ".xml") else value


def load_ids(path):
    with open(path, encoding="utf-8-sig") as f:
        return [normalise_id(line) for line in f if line.strip()]


def find_image(images_dir, img_id):
    for ext in IMAGE_EXTS:
        p = os.path.join(images_dir, img_id + ext)
        if os.path.isfile(p):
            return p
    # Case-insensitive fallback for unusual extensions/capitalisation.
    for name in os.listdir(images_dir):
        stem, ext = os.path.splitext(name)
        if stem == img_id and ext.lower() in (".jpg", ".jpeg", ".png"):
            return os.path.join(images_dir, name)
    raise FileNotFoundError(f"No image found for ID {img_id!r} in {images_dir}")


def find_xml(ann_dir, img_id):
    p = os.path.join(ann_dir, img_id + ".xml")
    if os.path.isfile(p):
        return p
    target = (img_id + ".xml").lower()
    for name in os.listdir(ann_dir):
        if name.lower() == target:
            return os.path.join(ann_dir, name)
    return None


def child_text(parent, tag):
    for child in list(parent):
        if child.tag.split("}")[-1].lower() == tag.lower():
            return child.text
    return None


def load_points_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    pts = []
    for obj in root.iter():
        if obj.tag.split("}")[-1].lower() != "object":
            continue
        point = None
        for node in obj.iter():
            if node is not obj and node.tag.split("}")[-1].lower() == "point":
                point = node
                break
        if point is None:
            continue
        x = child_text(point, "x")
        y = child_text(point, "y")
        if x is None or y is None:
            continue
        pts.append((float(x), float(y)))
    return np.asarray(pts, dtype=np.float32).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True,
                    help="IOCfish5K root containing images/, annotations/, and *_id.txt")
    ap.add_argument("--out", required=True,
                    help="output root for train/val/test prepared folders")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    choices=["train", "val", "test"])
    ap.add_argument("--max_size", type=int, default=2048)
    ap.add_argument("--min_size", type=int, default=512)
    ap.add_argument("--allow_missing_annotations", action="store_true",
                    help="not recommended: write an empty point map when an XML is missing")
    args = ap.parse_args()

    images_dir = os.path.join(args.data_path, "images")
    ann_dir = os.path.join(args.data_path, "annotations")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Missing image directory: {images_dir}")
    if not os.path.isdir(ann_dir):
        raise FileNotFoundError(f"Missing annotation directory: {ann_dir}")

    summary = {}
    for split in args.splits:
        id_file = os.path.join(args.data_path, SPLIT_FILES[split])
        if not os.path.isfile(id_file):
            raise FileNotFoundError(f"Missing split list: {id_file}")
        ids = load_ids(id_file)
        if not ids:
            raise ValueError(f"No IDs found in {id_file}")

        img_out = os.path.join(args.out, split, "images_2048")
        gt_out = os.path.join(args.out, split, "gt_detr_map_2048")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(gt_out, exist_ok=True)

        n_written, total_pts, missing = 0, 0, []
        for img_id in ids:
            src = find_image(images_dir, img_id)
            xml_path = find_xml(ann_dir, img_id)
            if xml_path is None:
                if not args.allow_missing_annotations:
                    missing.append(img_id)
                    if len(missing) <= 10:
                        print(f"[missing XML] {img_id}")
                    continue
                pts = np.zeros((0, 2), np.float32)
            else:
                pts = load_points_xml(xml_path)

            img = cv2.imread(src, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"OpenCV could not read image: {src}")
            h, w = img.shape[:2]
            r1 = args.max_size / max(h, w) if max(h, w) >= args.max_size else 1.0
            h2, w2 = h * r1, w * r1
            r2 = args.min_size / min(h2, w2) if min(h2, w2) <= args.min_size else 1.0
            rate = r1 * r2

            if rate != 1.0:
                img = cv2.resize(img, (0, 0), fx=rate, fy=rate,
                                 interpolation=cv2.INTER_CUBIC)
            pts = pts * rate
            kh, kw = img.shape[:2]
            kpoint = np.zeros((kh, kw), dtype=np.uint8)
            for x, y in pts:
                xi, yi = int(round(float(x))), int(round(float(y)))
                if 0 <= yi < kh and 0 <= xi < kw:
                    kpoint[yi, xi] = 1

            # The image is stored once as JPEG. HDF5 stores only the point map;
            # patched_official/image.py reads the JPEG directly to save disk.
            stem = img_id
            image_file = os.path.join(img_out, stem + ".jpg")
            h5_file = os.path.join(gt_out, stem + ".h5")
            if not cv2.imwrite(image_file, img):
                raise RuntimeError(f"Could not write {image_file}")
            with h5py.File(h5_file, "w") as hf:
                hf.create_dataset("kpoint", data=kpoint, compression="gzip",
                                  compression_opts=1, shuffle=True)

            n_written += 1
            total_pts += len(pts)
            if n_written % 500 == 0:
                print(f"{split}: {n_written}/{len(ids)} prepared", flush=True)

        if missing:
            raise RuntimeError(
                f"{split}: {len(missing)} XML annotations are missing. "
                f"First IDs: {missing[:10]}. Check split IDs and annotation filenames. "
                "No incomplete split summary was accepted."
            )
        summary[split] = (n_written, total_pts)
        print(f"{split}: {n_written} images, {total_pts} points, "
              f"average {total_pts / max(n_written, 1):.2f} points/image")

    print("\\nPreparation summary:")
    for split, (n, pts) in summary.items():
        print(f"{split}: {n} images | {pts} points")


if __name__ == "__main__":
    main()
