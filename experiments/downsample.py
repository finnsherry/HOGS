"""Downsample a dataset with a box filter, to fit on coarse data and test on fine data.

Reads dataset/<dataset>/fine/<name>.npz and writes dataset/<dataset>/coarse/<name>.npz. Each file
holds an array under the dataset's `key` whose last `dim` axes are images (2D) or volumes (3D);
those axes are downsampled, any leading ones (e.g. a stack of images) kept. Each coarse voxel is
the mean of a factor^dim block, stored as float32. A `spacing` (mm per axis) is multiplied by the
factor, any other arrays are copied, and `factor` is added.

    Pancreas-CT  one file per volume, fine/<PatientID>.npz, with `hu` (nz, ny, nx) and `spacing`,
                 see dataset/Pancreas-CT/preprocess.py
    MNIST        one file with all (test) images, fine/MNIST.npz, with `images` (n, 28, 28)

Every downsampled dimension must be divisible by the factor, so the coarse data covers exactly the
same region as the fine data (Pancreas-CT's preprocessing takes care of this; 28 is divisible by 2
and 4).

If dataset/<dataset>/masks/<name>.npz exist, each array is first masked with them (`mask`, bool,
same shape), unless --no-mask is given: everything outside is set to the dataset's `fill` value
(for Pancreas-CT, air, so the table and everything else outside the body is removed; the masks
are made by dataset/Pancreas-CT/preprocess.py).

Run from anywhere, e.g. `python experiments/downsample.py MNIST --factor 2`.
"""

import argparse
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "dataset"
DATASETS = {
    "Pancreas-CT": dict(key="hu", dim=3, fill=-1000.0),
    "MNIST": dict(key="images", dim=2, fill=0.0),
}


def box_downsample(x, factor, dim):
    """Mean over factor^dim blocks of the last `dim` axes of x."""
    lead, grid = x.shape[:x.ndim - dim], x.shape[x.ndim - dim:]
    if any(n % factor for n in grid):
        raise ValueError(f"shape {grid} is not divisible by {factor}")
    blocks = x.reshape(*lead, *[m for n in grid for m in (n // factor, factor)])
    axes = tuple(len(lead) + 2 * i + 1 for i in range(dim))
    return blocks.mean(axis=axes, dtype=np.float64).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=list(DATASETS))
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--no-mask", action="store_true", help="do not mask the data first")
    args = ap.parse_args()
    settings = DATASETS[args.dataset]
    key, dim = settings["key"], settings["dim"]

    root = DATA / args.dataset
    out = root / "coarse"
    if out.is_symlink():
        raise SystemExit(f"{out} is a symlink (to {out.resolve()}); replace it by a directory to write here")
    out.mkdir(exist_ok=True)
    paths = sorted((root / "fine").glob("*.npz"))
    if not paths:
        raise SystemExit(f"no .npz files in {root / 'fine'}")
    for path in paths:
        with np.load(path) as f:
            data = dict(f)
        x = data[key].astype(np.float32)
        mask_path = root / "masks" / path.name
        if mask_path.exists() and not args.no_mask:
            with np.load(mask_path) as f:
                x = np.where(f["mask"], x, np.float32(settings["fill"]))
        data[key] = box_downsample(x, args.factor, dim)
        if "spacing" in data:
            data["spacing"] = data["spacing"] * args.factor
        np.savez_compressed(out / path.name, **data, factor=args.factor)
        print(f"{path.stem}: {x.shape} -> {data[key].shape}", flush=True)
