# 🐷 HOGS 🐷
This repository contains code for higher order Gaussian splatting (HOGS) of 2D images and 3D volumes, as described in [[1]](#1). The results of [[1]](#1) can be reproduced with the `2D_MNIST.ipynb` and `3D_Pancreas-CT.ipynb` notebooks in the `experiments` directory.

A higher order Gaussian splat with mean $p$ and frame $A$ (covariance $AA^\top$) is a Gaussian times a quadratic polynomial in Hermite form,
$$f(x) = \Big(c + b^\top y + \sum_{jk} H_{jk}(y_j y_k - \delta_{jk})\Big) e^{-|y|^2/2}, \qquad y = A^{-1}(x - p),$$
with coefficients $(c, b, H)$: 10 in 3D, 6 in 2D. A volume (or image) is modelled as the sum of its splats, clamped at 0, and the splats are fitted directly on the voxel (or pixel) grid.

## Installation
The core functionality requires a CUDA GPU, since the voxelizer is written in Triton, and (in brackets the versions that we used):
* `python` (3.14.4)
* `torch` (2.15.0+cu134)
* `triton` (3.9.0)
* `numpy` (2.5.4)

To reproduce the experiments, one additionally needs:
* `jupyter` (1.1.1)
* `matplotlib` (3.11.2)

Install the package into your Python environment by running, in the root directory of this repository,
```
pip install -e .
```
or `pip install -e ".[experiments]"` to include the dependencies of the experiments.

## Usage
```python
import torch
import hogs

u = ...                                          # nonnegative volume (nz, ny, nx) or image (ny, nx), torch tensor on the GPU
config = hogs.FitConfig(n_splats=20000, order=2)
splats = hogs.fit(u, spacing=(1.0, 1.0, 1.0), config=config)
rec = hogs.render(splats)
print(hogs.evaluate(rec, u))
hogs.save("splats.npz", splats)                  # and hogs.load("splats.npz") to get them back on the GPU
```

| Function | Description |
| -------- | ----------- |
| `hogs.fit(u, spacing, config)` | Fit splats to a nonnegative volume or image `u` with voxel `spacing` (mm, one value per axis); the dimension is taken from `u`. Returns the splats (`means`, `frames`, `coefficients`, as CUDA tensors) and fit statistics as a dict. |
| `hogs.fit_batch(us, spacings, config)` | Fit a list of volumes or images (all 2D or all 3D, shapes and spacings may differ) at once, as independent fits; returns a list of results like `fit`. Much faster for many small images. |
| `hogs.FitConfig` | Fitting parameters: number of splats, polynomial `order` (0: plain Gaussians, 1 or 2), learning rates, relocation of dead splats, etc. |
| `hogs.render(splats)` | Render a fit on a voxel grid, by default the one it was fitted on. `hogs.render_batch` renders a list of fits at once. |
| `hogs.voxelize(means, frames, coefficients, shape, spacing)` | Differentiable evaluation of a sum of splats on a voxel grid, optionally averaged over each voxel. `hogs.voxelize_batch` does the same for a batch of grids, with a grid index per splat. |
| `hogs.save(path, splats)`, `hogs.load(path)` | Save a fit as a `.npz` file, and load it back (arrays as CUDA tensors). |
| `hogs.evaluate(rec, u)` | RMSE, PSNR and SSIM of a reconstruction. |

All tensors are expected on the (default) CUDA device. Coordinates are in mm and ordered (z, y, x), or (y, x) in 2D, like the arrays, with the grid's corner at the origin.

The tests (which need a GPU) are run with `python tests/test_hogs.py`.

## Data
The 2D experiments use the MNIST test digits [[2]](#2). MNIST no longer seems to be available from http://yann.lecun.com/exdb/mnist/, but can be found on mirrors such as https://www.kaggle.com/datasets/hojjatk/mnist-dataset. Put `t10k-images-idx3-ubyte.gz` in `experiments/dataset/MNIST` and convert it with the `preprocess.py` script there.

The 3D experiments use the Pancreas-CT dataset [[3]](#3) from The Cancer Imaging Archive, which can be downloaded with the `.tcia` manifest in `experiments/dataset/Pancreas-CT`  using the `tcia-data-retriever` Python package and converted with the `preprocess.py` script there.

The coarse versions of both datasets are made with `experiments/downsample.py`.

## Cite
If you use this code in your own work, please cite our paper:

<a id="1">[1]</a> "Higher Order Gaussian Splatting."
```
@misc{HOGS,
  title =        {{Higher Order Gaussian Splatting 🐷}}
}
```

If you use the data, please also cite:

<a id="2">[2]</a> L. Bottou, C. Cortes, J. S. Denker, et al. "Comparison of classifier methods: a case study in handwritten digit recognition." International Conference on Pattern Recognition (ICPR), 1994. DOI: [10.1109/ICPR.1994.576879](https://doi.org/10.1109/ICPR.1994.576879).
```
@inproceedings{Bottou1994ComparisonRecognition,
  author        = {Bottou, L\'eon and Cortes, Corinna and Denker, John S. and others},
  title         = {Comparison of classifier methods: a case study in handwritten digit recognition},
  booktitle     = {International Conference on Pattern Recognition},
  year          = {1994},
  doi           = {10.1109/ICPR.1994.576879},
}
```

<a id="3">[3]</a> H. Roth, A. Farag, E. B. Turkbey, L. Lu, J. Liu, and R. M. Summers. "Data From Pancreas-CT (Version 2) [Data set]." The Cancer Imaging Archive, 2016. DOI: [10.7937/K9/TCIA.2016.tNB1kqBU](https://doi.org/10.7937/K9/TCIA.2016.tNB1kqBU).
```
@misc{Roth2016PancreasCT,
  author        = {Roth, H. and Farag, A. and Turkbey, E.B. and Lu, L. and Liu, J. and Summers, R.M.},
  title         = {Data From Pancreas-CT (Version 2) [Data set]},
  publisher     = {The Cancer Imaging Archive},
  howpublished  = {Online},
  year          = {2016},
  doi           = {10.7937/K9/TCIA.2016.tNB1kqBU},
}
```
