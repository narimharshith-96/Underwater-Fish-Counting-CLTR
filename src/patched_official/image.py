import h5py
from PIL import Image
import numpy as np


def load_data(img_path, args, train=True):
    """Load the prepared JPEG and its point map.

    The point map is stored in the sibling gt_detr_map_2048 directory.
    Reading the JPEG directly avoids storing a second uncompressed copy of
    every image inside each HDF5 file.
    """
    gt_path = img_path.replace(".jpg", ".h5").replace("images_2048", "gt_detr_map_2048")
    with h5py.File(gt_path, "r") as gt_file:
        kpoint = np.asarray(gt_file["kpoint"])
    img = Image.open(img_path).convert("RGB")
    return img.copy(), kpoint.copy()


def load_data_test(img_path, args, train=True):
    return Image.open(img_path).convert("RGB")
