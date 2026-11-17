"""Higher order Gaussian splatting (HOGS): 2D images and 3D volumes as sums of Gaussians times
quadratic polynomials.

    hogs.splats     the splat profile and its parametrisation
    hogs.voxelizer  differentiable rendering of splats on pixel or voxel grids (Triton kernels, needs a GPU)
    hogs.fitting    fitting splats to a volume
    hogs.metrics    RMSE, PSNR and 3D SSIM
"""

from hogs.fitting import FitConfig, fit, render
from hogs.metrics import evaluate
from hogs.splats import frame
from hogs.voxelizer import voxelize

__all__ = ["FitConfig", "evaluate", "fit", "frame", "render", "voxelize"]
