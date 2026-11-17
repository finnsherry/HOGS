# 🐷 HOGS 🐷
This repository contains code for higher order Gaussian splatting (HOGS) of 2D images and 3D volumes, as described in [[1]](#1). The results of [[1]](#1) can be reproduced with the `denoising.ipynb` notebook in the `experiments` directory.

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
rec = hogs.render(splats, device="cuda")
print(hogs.evaluate(rec, u))
```

| Function | Description |
| -------- | ----------- |
| `hogs.fit(u, spacing, config)` | Fit splats to a nonnegative volume or image `u` with voxel `spacing` (mm, one value per axis); the dimension is taken from `u`. Returns the splats (`means`, `frames`, `coefficients`) and fit statistics as a dict of numpy arrays, ready for `np.savez`. |
| `hogs.fit_batch(us, spacings, config)` | Fit a list of volumes or images (all 2D or all 3D, shapes and spacings may differ) at once, as independent fits; returns a list of results like `fit`. Much faster for many small images. |
| `hogs.FitConfig` | Fitting parameters: number of splats, polynomial `order` (0: plain Gaussians, 1 or 2), learning rates, relocation of dead splats, etc. |
| `hogs.render(splats, device)` | Render a fit on a voxel grid, by default the one it was fitted on. `hogs.render_batch` renders a list of fits at once. |
| `hogs.voxelize(means, frames, coefficients, shape, spacing)` | Differentiable evaluation of a sum of splats on a voxel grid, optionally averaged over each voxel. `hogs.voxelize_batch` does the same for a batch of grids, with a grid index per splat. |
| `hogs.evaluate(rec, u)` | RMSE, PSNR and SSIM of a reconstruction. |

Coordinates are in mm and ordered (z, y, x), or (y, x) in 2D, like the arrays, with the grid's corner at the origin.

The tests (which need a GPU) are run with `python tests/test_hogs.py`.

## Cite
If you use this code in your own work, please cite our paper:

<a id="1">[1]</a> "Higher Order Gaussian Splatting."
```
@misc{HOGS,
  title =        {{Higher Order Gaussian Splatting 🐷}}
}
```
