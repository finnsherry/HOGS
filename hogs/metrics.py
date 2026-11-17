"""Image quality metrics for volumes and images: RMSE, PSNR and SSIM."""

import math

import torch
import torch.nn.functional as F


def ssim3d(x, y, data_range, window=7, sigma=1.5, chunk=None, mask=None):
    """Mean SSIM of x and y (3D, or 2D) with a Gaussian window (in voxels), over the valid region (and
    within `mask`, a bool tensor like x, if given: the mean of the SSIM map over the masked voxels).

    With `chunk`, the SSIM map is computed in slabs of `chunk` slices, to save memory.
    """
    r = window // 2
    if chunk is not None:
        total, count = 0.0, 0
        for z in range(0, x.shape[0] - 2 * r, chunk):
            n = min(chunk, x.shape[0] - 2 * r - z)
            sl = slice(z, z + n + 2 * r)
            if mask is None:
                total += ssim3d(x[sl], y[sl], data_range, window, sigma).item() * n
                count += n
            else:
                m = mask[sl][(slice(r, -r),) * x.dim()]
                k = m.sum().item()
                if k:
                    total += ssim3d(x[sl], y[sl], data_range, window, sigma, mask=mask[sl]).item() * k
                    count += k
        return total / count
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    g = (g / g.sum()).expand(5, window).contiguous()
    v = torch.stack([x, y, x * x, y * y, x * y])[None]
    conv = {2: F.conv2d, 3: F.conv3d}[x.dim()]
    for dim in range(x.dim()):
        shape = [5, 1] + [1] * x.dim()
        shape[2 + dim] = window
        v = conv(v, g.reshape(shape), groups=5)
    mx, my, xx, yy, xy = v[0]
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    sxx, syy, sxy = xx - mx * mx, yy - my * my, xy - mx * my
    ssim = (2 * mx * my + c1) * (2 * sxy + c2) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return ssim.mean() if mask is None else ssim[mask[(slice(r, -r),) * x.dim()]].mean()


@torch.no_grad()
def evaluate(rec, u, mask=None):
    """RMSE, PSNR (dB) and SSIM of rec against u, PSNR and SSIM with the data range [0, max u]. With
    `mask` (bool, like u), over the masked voxels only (for SSIM: the SSIM map averaged over them)."""
    data_range = u.max().item()
    err = (rec - u).pow(2)
    rmse = (err.mean() if mask is None else err[mask].mean()).sqrt().item()
    return dict(rmse=rmse, psnr_db=20 * math.log10(data_range / rmse),
                ssim=ssim3d(rec, u, data_range, chunk=16, mask=mask))
