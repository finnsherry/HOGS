"""Convert the MNIST test images into one file.

Only the 10000 test images are used: the experiments fit each image on its own, so there is no
training, and the test set is plenty.

Input: fine/t10k-images-idx3-ubyte.gz (the original IDX file).

Output: fine/MNIST.npz, holding `images` (uint8, shape (10000, 28, 28)) and `spacing` ((1, 1):
pixels as the unit of length). Downsample it with experiments/downsample.py.
"""

import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
FILE = "t10k-images-idx3-ubyte.gz"


def read_idx_images(path):
    """uint8 images (n, rows, cols) from a gzipped IDX file."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic, n, rows, cols = np.frombuffer(data, dtype=">u4", count=4)
    if magic != 2051:
        raise ValueError(f"{path}: not an IDX image file (magic number {magic})")
    images = np.frombuffer(data, dtype=np.uint8, offset=16)
    if images.size != n * rows * cols:
        raise ValueError(f"{path}: expected {n} x {rows} x {cols} pixels, got {images.size}")
    return images.reshape(n, rows, cols)


if __name__ == "__main__":
    images = read_idx_images(ROOT / "fine" / FILE)
    np.savez_compressed(ROOT / "fine" / "MNIST.npz", images=images, spacing=np.array([1.0, 1.0]))
    print(f"MNIST: {images.shape}, {images.dtype}, values {images.min()}..{images.max()}")
