"""Higher order Gaussian splatting (HOGS): 2D images and 3D volumes as sums of Gaussians times
quadratic polynomials.

    hogs.splats     the splat profile and its parametrisation
    hogs.voxelizer  differentiable rendering of splats on pixel or voxel grids (Triton kernels, needs a GPU)
    hogs.fitting    fitting splats to a volume, and saving and loading fits
    hogs.metrics    RMSE, PSNR and 3D SSIM
"""

from hogs.fitting import FitConfig, fit, fit_batch, load, render, render_batch, save
from hogs.metrics import evaluate, evaluate_batch
from hogs.splats import frame
from hogs.voxelizer import unflatten, voxelize, voxelize_batch

__all__ = ["FitConfig", "evaluate", "evaluate_batch", "fit", "fit_batch", "frame", "load", "render",
           "render_batch", "save", "unflatten", "voxelize", "voxelize_batch"]
