"""Fit a volume (3D) or image (2D) with a fixed number of higher order Gaussian splats (see
hogs.splats). `fit` returns the splats and the fit's statistics as a dict of arrays, with the
`FitConfig` it used; `render` renders it. The dimension is that of the data; below, "voxel" also
means pixel.

The volume u >= 0 is fitted as max(0, sum of the splats), by comparing it directly with the
voxels (no projections). Coordinates are in mm and ordered (z, y, x) (or (y, x)) like the arrays,
with the volume's corner at the origin, so voxel (i, j, k) has its centre at
((i, j, k) + 0.5) * spacing.
Coarse voxels are box averages, so by default the splats are compared to the data after the box
convolution (see hogs.voxelizer).

Placement is adaptive but the count is fixed and the initialisation deterministic (the fit
itself is not quite: the voxelizer's atomic adds sum in a varying order, so runs differ in the last
bits and drift apart a little over the iterations):
  1. Splat centres are drawn by systematic sampling (evenly spaced quantiles of the cumulative sum
     over voxels in C order) of the weights u / mean(u) + edge_weight * |grad u| / mean(|grad u|),
     so dense and high-contrast regions get more splats and empty space none.
  2. Each starts isotropic, with sigma = sigma_init * its mean distance to 3 nearest neighbours,
     c that makes a lattice at that spacing sum to u, and b = H = 0.
  3. The coefficients are fitted alone for `coefficient_iters`, then all parameters together.
     Every `relocate_every` iterations, splats whose coefficients have dropped below
     `dead_threshold` (in norm) move to where the fit is off, by systematic sampling of
     |residual|, with c = residual (as in 3DGS-MCMC, which keeps the count fixed instead of cloning
     and pruning), and their Adam state reset (first moments to 0, second moments to the median
     over the other splats, so that their first steps are not inflated).
The loss is the MSE of the clamped sum, except that where u > 0 the unclamped sum is used, so
that a negative sum there still gets a gradient, and that where u = 0 a negative sum costs
negative_weight times its square. Without that, a few percent of the mass would be negative, where
u = 0, so the volume would not be the plain sum of its splats. Each fit reports the negative mass
as a fraction of the positive one.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from hogs.metrics import evaluate
from hogs.splats import Decoder, fields, join_raw, order_mask, split_raw
from hogs.voxelizer import voxelize


def option(default, help):
    return field(default=default, metadata={"help": help})


@dataclass(frozen=True)
class FitConfig:
    """The fitting parameters, see the module docstring."""
    n_splats: int = option(20000, "number of splats")
    order: int = option(2, "degree of the polynomial (0, 1 or 2)")
    truncate: float = option(3.5, "cut-off, in Mahalanobis distance")
    edge_weight: float = option(1.0, "weight of |grad u| in the placement")
    sigma_init: float = option(0.65, "in units of the nearest-neighbour distance")
    sigma_min: float = option(0.2, "mm")
    sigma_max: float = option(20.0, "mm")
    point_sample: bool = option(False, "compare at voxel centres, not box means")
    coefficient_iters: int = option(200, "iterations fitting the coefficients alone")
    iters: int = option(1500, "iterations fitting all parameters")
    lr_means: float = option(1.0, "Adam lr of the means, in voxels")
    lr_scales: float = option(0.08, "Adam lr of the raw (pre-sigmoid) scales")
    lr_rotations: float = option(0.3, "Adam lr of the raw rotations (quaternions in 3D, complex numbers in 2D)")
    lr_coefficients: float = option(0.015, "Adam lr of the coefficients")
    lr_final: float = option(0.3, "final lr as a fraction of the initial")
    relocate_every: int = option(100, "iterations between relocations")
    relocate_until: int = option(1000, "last iteration that relocates")
    relocate_max: float = option(0.05, "max fraction of the splats moved at once")
    dead_threshold: float = option(0.01, "|coefficients| below which a splat is dead")
    negative_weight: float = option(0.01, "weight of the squared negative part of the sum where u = 0")


def systematic_sample(w, n):
    """Flat indices of n voxels at evenly spaced quantiles of the cumulative weights (deterministic)."""
    c = torch.cumsum(w.reshape(-1).double(), 0)
    t = (torch.arange(n, device=w.device, dtype=torch.float64) + 0.5) * (c[-1] / n)
    return torch.searchsorted(c, t).clamp_max(len(c) - 1)


def knn_distance(x, k=3, chunk=2048):
    """Mean distance from each point to its k nearest neighbours."""
    return torch.cat([torch.cdist(x[i:i + chunk], x).topk(k + 1, largest=False).values[:, 1:].mean(-1)
                      for i in range(0, len(x), chunk)])


def init_raw(u, decoder, n, edge_weight, sigma_init):
    """Deterministic raw parameters for n splats placed by systematic sampling."""
    grad = torch.stack(torch.gradient(u), -1).norm(dim=-1)
    w = u / u.mean() + edge_weight * grad / grad.mean().clamp_min(1e-12)
    idx = systematic_sample(w, n)
    # A voxel is drawn twice only if it holds more than 1/n of the total weight.
    vox = torch.stack(torch.unravel_index(idx, u.shape), -1).float() + 0.5
    sigma = sigma_init * knn_distance(vox * decoder.spacing)
    # A lattice of isotropic Gaussians with sigma = sigma_init * spacing sums to
    # c (2 pi)^(d/2) sigma_init^d, independent of the spacing.
    d = u.dim()
    c = u.reshape(-1)[idx] / ((2 * math.pi * sigma_init ** 2) ** (d / 2))

    raw = torch.zeros(n, sum(fields(d).values()), device=u.device)
    p = split_raw(raw, d)                                    # views into raw
    p["means"][:] = vox
    p["scales"][:] = decoder.raw_scale(sigma)[:, None]
    p["rotations"][:, 0] = 1.0                               # the identity
    p["coefficients"][:, 0] = c
    return raw


def error(rec, u, body, negative_weight):
    """The clamped sum minus u, except where u > 0 (`body`), where the sum is not clamped, and with
    the negative part weighted by sqrt(negative_weight) where u = 0 (see the loss)."""
    return torch.where(body, rec - u, rec.clamp_min(0) + math.sqrt(negative_weight) * rec.clamp_max(0))


@torch.no_grad()
def relocate(params, opt, u, rec, decoder, config):
    """Move dead splats to where |residual| is largest; return how many were moved."""
    n = len(params["means"])
    dead = (params["coefficients"] * order_mask(config.order, u.dim(), u.device)).norm(dim=-1) < config.dead_threshold
    dead = dead.nonzero()[:, 0][:int(config.relocate_max * n)]
    if len(dead) == 0:
        return 0
    r = -error(rec, u, u > 0, config.negative_weight)
    idx = torch.unique(systematic_sample(r.abs(), len(dead)))
    dead = dead[:len(idx)]
    params["means"][dead] = torch.stack(torch.unravel_index(idx, u.shape), -1).float() + 0.5
    params["scales"][dead] = decoder.raw_scale(decoder.spacing.max())
    params["rotations"][dead] = 0
    params["rotations"][dead, 0] = 1.0
    params["coefficients"][dead] = 0
    params["coefficients"][dead, 0] = r.reshape(-1)[idx]

    # Adam's step count is large by now, so zeroed moments would get no bias correction and make the
    # first steps several times the lr: the second moments get the median over the other splats.
    revived = torch.zeros(n, dtype=torch.bool, device=u.device)
    revived[dead] = True
    for p in params.values():
        state = opt.state.get(p, {})
        if "exp_avg" in state:
            state["exp_avg"][dead] = 0
            state["exp_avg_sq"][dead] = state["exp_avg_sq"][~revived].median(0).values
    return len(dead)


def fit(u, spacing, config=FitConfig(), log=print, log_every=100):
    """Fit splats to u (torch (nz, ny, nx) or (ny, nx), >= 0, on the GPU) with voxel `spacing` (mm,
    one float per axis); return a dict of numpy arrays to save.

    The splats are `means` (N, d), `frames` (N, d, d) and `coefficients` (N, 10 in 3D, 6 in 2D). Also returns
    `config` (as JSON), the fitting time and peak GPU memory (reserved), the metrics of
    `hogs.metrics.evaluate`, the fraction of dead splats and the negative mass as a fraction of the
    positive one.
    """
    device = u.device
    t0 = time.time()
    torch.cuda.empty_cache()   # else memory cached by earlier work counts as reserved
    torch.cuda.reset_peak_memory_stats(device)
    if u.dim() not in (2, 3) or len(spacing) != u.dim():
        raise ValueError(f"u must be 2D or 3D, with a spacing per axis: got shape {tuple(u.shape)}, spacing {spacing}")
    decoder = Decoder(torch.as_tensor(spacing, dtype=torch.float32, device=device), config.sigma_min,
                      config.sigma_max, config.order)
    box = not config.point_sample
    body = u > 0

    raw = init_raw(u, decoder, config.n_splats, config.edge_weight, config.sigma_init)
    params = {k: p.clone().requires_grad_() for k, p in split_raw(raw, u.dim()).items()}
    lrs = dict(means=config.lr_means, scales=config.lr_scales, rotations=config.lr_rotations,
               coefficients=config.lr_coefficients)

    def render_params(params):
        return voxelize(*decoder(join_raw(params)), u.shape, decoder.spacing, box=box, truncate=config.truncate,
                        order=config.order)

    def run(trainable, iters, stage, relocating):
        opt = torch.optim.Adam([{"params": [params[k]], "lr": lrs[k]} for k in trainable])
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=config.lr_final ** (1 / max(iters, 1)))
        t0, moved = time.time(), 0
        for it in range(1, iters + 1):
            rec = render_params(params)
            mse = error(rec, u, body, config.negative_weight).square().mean()
            opt.zero_grad(set_to_none=True)
            mse.backward()
            opt.step()
            sched.step()
            if relocating and it % config.relocate_every == 0 and it <= config.relocate_until:
                moved += relocate(params, opt, u, rec.detach(), decoder, config)
            if log is not None and (it % log_every == 0 or it == iters):
                log(f"  {stage} {it:5d}/{iters}  RMSE {mse.item() ** 0.5:.4g}  "
                    f"relocated {moved:6d}  ({(time.time() - t0) / it:.2f} s/it)")
        return moved

    run(["coefficients"], config.coefficient_iters, "coefficients", relocating=False)
    moved = run(list(params), config.iters, "all         ", relocating=True)

    with torch.no_grad():
        means, frames, coef = decoder(join_raw(params))
        rec = voxelize(means, frames, coef, u.shape, decoder.spacing, box=box, truncate=config.truncate,
                       order=config.order)
        negative = (-rec.clamp(max=0)).sum().item() / rec.clamp(min=0).sum().item()
        rec.clamp_min_(0)
    torch.cuda.synchronize(device)
    fit_time = time.time() - t0
    peak_mem = torch.cuda.max_memory_reserved(device) / 2 ** 20

    metrics = evaluate(rec, u)
    del rec
    np_ = lambda t: t.cpu().numpy()
    return dict(
        means=np_(means), frames=np_(frames), coefficients=np_(coef),
        order=config.order, truncate=config.truncate, box=box, shape=np.array(u.shape), spacing=np_(decoder.spacing),
        relocated=moved, time_s=fit_time, peak_mem_mib=peak_mem, **metrics,
        dead_fraction=(coef.norm(dim=-1) < config.dead_threshold).float().mean().item(), negative_fraction=negative,
        config=json.dumps(asdict(config)),
    )


@torch.no_grad()
def render(splats, device, shape=None, spacing=None):
    """u of a saved fit (see `fit`) on a voxel grid of `shape` and `spacing` (mm), by default those
    of the fitted volume."""
    shape = tuple(int(n) for n in (splats["shape"] if shape is None else shape))
    spacing = torch.as_tensor(np.asarray(splats["spacing"] if spacing is None else spacing), dtype=torch.float32,
                              device=device)
    means, frames, coef = (torch.as_tensor(np.asarray(splats[k]), device=device)
                           for k in ("means", "frames", "coefficients"))
    return voxelize(means, frames, coef, shape, spacing, box=bool(splats["box"]), truncate=float(splats["truncate"]),
                    order=int(splats["order"])).clamp_min_(0)
