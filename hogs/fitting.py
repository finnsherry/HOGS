"""
fitting
=======

Fit a volume (3D) or image (2D) with a fixed number of higher order Gaussian splats (see
hogs.splats). `fit` returns the splats (CUDA tensors) and the fit's statistics as a dict, with the
`FitConfig` it used; `render` renders it, and `save` and `load` store it as a .npz file. `fit_batch`
and `render_batch` do the same for a batch of images, with the per-image entries stacked. The
dimension is that of the data; below, "voxel" also means pixel.
"""

import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from hogs.splats import Decoder, n_coefficients
from hogs.voxelizer import unflatten, voxelize_batch


@dataclass(frozen=True)
class FitConfig:
    """The fitting parameters, see the module docstring."""
    n_splats: int = 20000           # number of splats
    order: int = 2                  # degree of the polynomial (0, 1 or 2)
    truncate: float = 3.5           # cut-off, in Mahalanobis distance
    edge_weight: float = 1.0        # weight of |grad u| in the placement
    sigma_init: float = 0.65        # in units of the nearest-neighbour distance
    sigma_min: float = 0.2          # mm
    sigma_max: float = 20.0         # mm
    point_sample: bool = False      # compare at voxel centres, not box means
    coefficient_iters: int = 200    # iterations fitting the coefficients alone
    iters: int = 1500               # iterations fitting all parameters
    lr_means: float = 1.0           # Adam lr of the means, in voxels
    lr_scales: float = 0.08         # Adam lr of the raw (pre-sigmoid) scales
    lr_rotations: float = 0.3       # Adam lr of the raw rotations (quaternions in 3D, complex numbers in 2D)
    lr_coefficients: float = 0.015  # Adam lr of the coefficients
    lr_final: float = 0.3           # final lr as a fraction of the initial
    relocate_every: int = 100       # iterations between relocations
    relocate_until: int = 1000      # last iteration that relocates
    relocate_max: float = 0.05      # max fraction of the splats moved at once (at least 1)
    dead_threshold: float = 0.01    # |coefficients| below which a splat is dead
    negative_weight: float = 0.01   # weight of the squared negative part of the sum where u = 0


def systematic_sample(w, n):
    """Flat indices of n voxels at evenly spaced quantiles of the cumulative weights (deterministic)."""
    c = torch.cumsum(w.reshape(-1).double(), 0)
    t = (torch.arange(n, device=w.device, dtype=torch.float64) + 0.5) * (c[-1] / n)
    return torch.searchsorted(c, t).clamp_max(len(c) - 1)


def knn_distance(x, k=3, chunk=2048):
    """Mean distance from each point to its k nearest neighbours (all others if there are fewer;
    infinite for a single point)."""
    k = min(k, len(x) - 1)
    if k == 0:
        return torch.full((len(x),), torch.inf, device=x.device)
    return torch.cat([torch.cdist(x[i:i + chunk], x).topk(k + 1, largest=False).values[:, 1:].mean(-1)
                      for i in range(0, len(x), chunk)])


def init_params(u, spacing, decoder, n, edge_weight, sigma_init):
    """Deterministic raw parameters (a dict, see `Decoder`) for n splats placed by systematic
    sampling on u, with voxel `spacing` (mm)."""
    grad = torch.stack(torch.gradient(u), -1).norm(dim=-1)
    w = u / u.mean() + edge_weight * grad / grad.mean().clamp_min(1e-12)
    idx = systematic_sample(w, n)
    # A voxel is drawn twice only if it holds more than 1/n of the total weight.
    vox = torch.stack(torch.unravel_index(idx, u.shape), -1).float() + 0.5
    sigma = sigma_init * knn_distance(vox * spacing)
    # A lattice of isotropic Gaussians with sigma = sigma_init * spacing sums to
    # c (2 pi)^(d/2) sigma_init^d, independent of the spacing.
    d = u.dim()
    c = u.reshape(-1)[idx] / ((2 * math.pi * sigma_init ** 2) ** (d / 2))

    rotations = torch.zeros(n, {2: 2, 3: 4}[d], device=u.device)
    rotations[:, 0] = 1.0
    coefficients = torch.zeros(n, n_coefficients(d), device=u.device)
    coefficients[:, 0] = c
    return dict(means=vox, scales=decoder.raw_scale(sigma)[:, None].repeat(1, d), rotations=rotations,
                coefficients=coefficients)


def error(rec, u, body, negative_weight):
    """The clamped sum minus u, except where u > 0 (`body`), where the sum is not clamped, and with
    the negative part weighted by sqrt(negative_weight) where u = 0 (see the loss)."""
    return torch.where(body, rec - u, rec.clamp_min(0) + math.sqrt(negative_weight) * rec.clamp_max(0))


@torch.no_grad()
def relocate(params, opt, us, recs, spacings, decoder, config):
    """Move dead splats to where |residual| is largest, per image; return how many were moved.

    The splats are those of the images us (with their renders recs and spacings), n = N / len(us)
    consecutive ones per image."""
    n = len(params["means"]) // len(us)
    coefs = decoder.coefficients(params)
    moved = []
    for b, (u, rec, spacing) in enumerate(zip(us, recs, spacings)):
        rows = slice(b * n, (b + 1) * n)
        coef = coefs[rows]
        dead = (coef.norm(dim=-1) < config.dead_threshold).nonzero()[:, 0][:max(1, int(config.relocate_max * n))]
        if len(dead) == 0:
            continue
        r = -error(rec, u, u > 0, config.negative_weight)
        idx = torch.unique(systematic_sample(r.abs(), len(dead)))
        dead = dead[:len(idx)] + b * n
        params["means"][dead] = torch.stack(torch.unravel_index(idx, u.shape), -1).float() + 0.5
        params["scales"][dead] = decoder.raw_scale(spacing.max())
        params["rotations"][dead] = 0
        params["rotations"][dead, 0] = 1.0
        params["coefficients"][dead] = 0
        params["coefficients"][dead, 0] = r.reshape(-1)[idx]
        moved.append(dead)
    if not moved:
        return 0
    moved = torch.cat(moved)

    revived = torch.zeros(len(params["means"]), dtype=torch.bool, device=moved.device)
    revived[moved] = True
    for p in params.values():
        state = opt.state.get(p, {})
        if "exp_avg" in state:
            state["exp_avg"][moved] = 0
            state["exp_avg_sq"][moved] = state["exp_avg_sq"][~revived].median(0).values
    return len(moved)


PER_IMAGE = ("means", "frames", "coefficients", "shape", "spacing")   # stacked in a batch of fits


def fit(u, spacing, config=FitConfig(), log=print, log_every=100):
    """Fit splats to u (CUDA tensor (nz, ny, nx) or (ny, nx), >= 0) with voxel `spacing` (mm, one
    float per axis); return the fit as a dict, like `fit_batch` but without the leading batch axis
    (and with `shape` a tuple and `spacing` a list)."""
    fits = fit_batch([u], [spacing], config, log, log_every)
    return fits | {k: fits[k][0] for k in ("means", "frames", "coefficients")} | dict(
        shape=tuple(fits["shape"][0].tolist()), spacing=fits["spacing"][0].tolist())


def fit_batch(us, spacings, config=FitConfig(), log=print, log_every=100):
    """Fit config.n_splats splats to each of the volumes or images us (CUDA tensors, all 2D or all
    3D, >= 0; their shapes may differ) with voxel spacings `spacings` (mm, one float per axis each),
    all at once; return the B fits as one dict (see `save` to store it).

    The fits are independent: the loss is the sum of the images' losses and Adam's steps are
    per parameter. The dict holds the splats, `means` (B, n, d), `frames` (B, n, d, d) and
    `coefficients` (B, n, 10 in 3D, 6 in 2D), the grids' `shape` (B, d) and `spacing` (B, d), all
    as CUDA tensors, the rendering settings `order`, `truncate` and `box`, `config` (as JSON), and
    the fitting time and peak GPU memory (reserved) of the whole batch.
    """
    B, d = len(us), us[0].dim()
    device = us[0].device
    for u, spacing in zip(us, spacings, strict=True):
        if u.dim() != d or d not in (2, 3) or len(spacing) != d:
            raise ValueError(f"the images must all be 2D or all 3D, with a spacing per axis: got shape "
                             f"{tuple(u.shape)}, spacing {spacing}")
    t0 = time.time()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    spacings = torch.stack([torch.as_tensor(s, dtype=torch.float32) for s in spacings]).to(device)
    shapes = [tuple(u.shape) for u in us]
    shape_table = torch.tensor(shapes, device=device)
    n = config.n_splats
    batch = torch.arange(B, device=device).repeat_interleave(n)
    decoder = Decoder(spacings[batch], config.sigma_min, config.sigma_max, config.order)
    box = not config.point_sample
    u = torch.cat([x.reshape(-1) for x in us])
    body = u > 0
    weight = torch.cat([torch.full((x.numel(),), 1 / x.numel(), device=device) for x in us])

    inits = [init_params(x, s, decoder, n, config.edge_weight, config.sigma_init) for x, s in zip(us, spacings)]
    params = {k: torch.cat([p[k] for p in inits]).requires_grad_() for k in inits[0]}

    def run(trainable, iters, stage, relocating):
        opt = torch.optim.Adam([{"params": [params[k]], "lr": getattr(config, f"lr_{k}")} for k in trainable])
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=config.lr_final ** (1 / max(iters, 1)))
        t0, moved = time.time(), 0
        for it in range(1, iters + 1):
            rec = voxelize_batch(*decoder(params), batch, shape_table, spacings, box=box, truncate=config.truncate,
                                 order=config.order)
            loss = (weight * error(rec, u, body, config.negative_weight).square()).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if relocating and it % config.relocate_every == 0 and it <= config.relocate_until:
                moved += relocate(params, opt, us, unflatten(rec.detach(), shapes), spacings, decoder, config)
            if log is not None and (it % log_every == 0 or it == iters):
                log(f"  {stage:12} {it:5d}/{iters}  RMSE {(loss.item() / B) ** 0.5:.4g}  "
                    f"relocated {moved:6d}  ({(time.time() - t0) / it:.2f} s/it)")

    run(["coefficients"], config.coefficient_iters, "coefficients", relocating=False)
    run(list(params), config.iters, "all", relocating=True)

    with torch.no_grad():
        means, frames, coef = decoder(params)
        torch.cuda.synchronize(device)
        fit_time = time.time() - t0
        peak_mem = torch.cuda.max_memory_reserved(device) / 2 ** 20

    return dict(means=means.unflatten(0, (B, n)), frames=frames.unflatten(0, (B, n)),
                coefficients=coef.unflatten(0, (B, n)), shape=shape_table, spacing=spacings, order=config.order,
                truncate=config.truncate, box=box, time_s=fit_time, peak_mem_mib=peak_mem,
                config=json.dumps(asdict(config)))


@torch.no_grad()
def render(splats, shape=None, spacing=None):
    """u of a fit (see `fit`) on a voxel grid of `shape` and `spacing` (mm), by default those
    of the fitted volume."""
    fits = splats | {k: torch.as_tensor(splats[k], device="cuda")[None] for k in PER_IMAGE}
    return render_batch(fits, None if shape is None else [shape], None if spacing is None else [spacing])[0]


@torch.no_grad()
def render_batch(fits, shapes=None, spacings=None):
    """u of a batch of fits (see `fit_batch`) at once, on grids of `shapes` and `spacings` (mm,
    (B, d) each), by default those of the fitted volumes; a list of B tensors."""
    B, n = fits["means"].shape[:2]
    shapes = torch.as_tensor(fits["shape"] if shapes is None else shapes, dtype=torch.long, device="cuda")
    spacings = torch.as_tensor(fits["spacing"] if spacings is None else spacings, dtype=torch.float32,
                               device="cuda")
    batch = torch.arange(B, device="cuda").repeat_interleave(n)
    flat = voxelize_batch(*(fits[k].flatten(0, 1) for k in ("means", "frames", "coefficients")), batch, shapes,
                          spacings, box=bool(fits["box"]), truncate=float(fits["truncate"]), order=int(fits["order"]))
    return unflatten(flat.clamp_min_(0), [tuple(s) for s in shapes.tolist()])


def save(path, fit):
    """Save a fit (see `fit`), or any dict of tensors, arrays and scalars, as a .npz file."""
    np.savez_compressed(path, **{k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in fit.items()})


def load(path):
    """A fit saved with `save`: its arrays as CUDA tensors, its scalars as Python numbers or strings."""
    with np.load(path) as f:
        return {k: v.item() if v.ndim == 0 else torch.from_numpy(v).cuda() for k, v in f.items()}
