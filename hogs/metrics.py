"""
metrics
=======

Quality metrics for volumes and images: RMSE, PSNR and SSIM.
"""

import math

import torch
import torch.nn.functional as F


def _ssim_map(x, y, data_range, window, sigma):
    """SSIM maps (B, *valid) of a batch of images or volumes x and y (B, *grid), with a Gaussian
    window (in voxels), over the valid region; data_range is a float or (B,)."""
    B, d, r = len(x), x.dim() - 1, window // 2
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    g = g / g.sum()
    v = torch.stack([x, y, x * x, y * y, x * y], 1).reshape(1, 5 * B, *x.shape[1:])
    conv = F.conv2d if d == 2 else F.conv3d
    for dim in range(d):
        shape = [5 * B, 1] + [1] * d
        shape[2 + dim] = window
        v = conv(v, g.reshape(shape[1:]).expand(shape).contiguous(), groups=5 * B)
    mx, my, xx, yy, xy = v.reshape(B, 5, *v.shape[2:]).unbind(1)
    data_range = torch.as_tensor(data_range, dtype=x.dtype, device=x.device).reshape(-1, *[1] * d)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    sxx, syy, sxy = xx - mx * mx, yy - my * my, xy - mx * my
    return (2 * mx * my + c1) * (2 * sxy + c2) / ((mx * mx + my * my + c1) * (sxx + syy + c2))


def ssim(x, y, data_range, window=7, sigma=1.5, mask=None, chunk=16):
    """Mean SSIM of x and y (3D, or 2D) with a Gaussian window (in voxels), over the valid region and
    within `mask` (a bool tensor like x) if given: the mean of the SSIM map over the masked voxels.
    The SSIM map is computed in slabs of `chunk` slices, to save memory."""
    r = window // 2
    inner = (slice(r, -r),) * x.dim()
    if mask is None:
        mask = torch.ones_like(x, dtype=torch.bool)
    total, count = 0.0, 0
    for z in range(0, x.shape[0] - 2 * r, chunk):
        sl = slice(z, z + chunk + 2 * r)
        m = mask[sl][inner]
        total += _ssim_map(x[sl][None], y[sl][None], data_range, window, sigma)[0][m].sum().item()
        count += m.sum().item()
    return total / count


@torch.no_grad()
def evaluate(rec, u, mask=None):
    """RMSE, PSNR (dB) and SSIM of rec against u, PSNR and SSIM with the data range [0, max u]. With
    `mask` (bool, like u), over the masked voxels only (for SSIM: the SSIM map averaged over them)."""
    data_range = u.max().item()
    err = (rec - u).pow(2)
    rmse = (err.mean() if mask is None else err[mask].mean()).sqrt().item()
    return dict(rmse=rmse, psnr_db=20 * math.log10(data_range / rmse),
                ssim=ssim(rec, u, data_range, mask=mask))


@torch.no_grad()
def evaluate_batch(recs, us):
    """`evaluate` (without a mask) of each of a batch of reconstructions recs against us (B, *grid),
    at once: a dict of numpy arrays (B,). For many small images; the whole batch's SSIM maps are
    computed at once, so for large volumes use `evaluate`, which computes them in slabs."""
    data_range = us.flatten(1).max(1).values
    rmse = (recs - us).pow(2).flatten(1).mean(1).sqrt()
    ssim_ = _ssim_map(recs, us, data_range, 7, 1.5).flatten(1).mean(1)
    return {k: v.cpu().numpy() for k, v in dict(rmse=rmse, psnr_db=20 * torch.log10(data_range / rmse),
                                                    ssim=ssim_).items()}
