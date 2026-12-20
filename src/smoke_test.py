"""End-to-end smoke test of the OFFICIAL CLTR model through the adapted (device-agnostic)
single-process pipeline: synthetic points -> prepare_generic.py -> make_npydata_generic.py
-> run_train.py (a few tiny epochs, CPU-friendly) -> eval.

    python smoke_test.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def make_raw_dataset(root, n_train=6, n_test=3, size=(300, 380)):
    rng = np.random.default_rng(0)
    for split, n in (("train_data", n_train), ("test_data", n_test)):
        os.makedirs(f"{root}/{split}/images")
        os.makedirs(f"{root}/{split}/points")
        for i in range(n):
            h, w = size
            img = rng.integers(0, 60, (h, w, 3)).astype(np.uint8)
            m = rng.integers(20, 60)
            pts = np.stack([rng.uniform(10, w - 10, m), rng.uniform(10, h - 10, m)], 1)
            for x, y in pts:
                img[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4] = 255
            Image.fromarray(img).save(f"{root}/{split}/images/IMG_{i}.jpg")
            np.savetxt(f"{root}/{split}/points/IMG_{i}.txt", pts, fmt="%.2f")


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)


if __name__ == "__main__":
    root = tempfile.mkdtemp()
    npydir = tempfile.mkdtemp()
    try:
        make_raw_dataset(root)
        run([sys.executable, "prepare_generic.py", "--data_path", root, "--splits", "train_data", "test_data",
             "--max_size", "380", "--min_size", "300"])
        run([sys.executable, "make_npydata_generic.py", "--data_path", root, "--out_dir", npydir, "--name", "smoke"])
        for extra in ([], ["--no_kmo"]):
            print("\n===", "KMO ablation (channel_point=2)" if extra else "full KMO (channel_point=3)")
            run([sys.executable, "run_train.py",
                 "--train_npy", f"{npydir}/smoke_train.npy", "--val_npy", f"{npydir}/smoke_val.npy",
                 "--epochs", "1", "--test_per_epoch", "1", "--batch_size", "2", "--crop_size", "128",
                 "--num_queries", "300", "--workers", "0", "--no_pretrained",
                 "--out", os.path.join(root, "runs" + "".join(extra))]
                + extra)
        print("\nSMOKE TEST PASSED")
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(npydir, ignore_errors=True)
