"""
voxelizer
=========

Differentiable voxelisation of splats: Gaussians times quadratic polynomials, with Triton kernels.
"""

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hogs.splats import n_upper, sym, upper

BLOCK = tl.constexpr(256)

# Device functions, called from the kernels. Triton types them as JITFunction, whose __call__ always
# raises (outside a kernel), so type checkers would take everything after a call as unreachable. For
# the same reason, the kernels use tl.full and tl.reduce rather than tl.zeros and tl.sum.
device = triton.jit
if TYPE_CHECKING:
    def device(fn):
        return fn


def mm(X, Y):
    """Batched small matrix product, elementwise: the backward of torch's bmm is slow for (N, 3, 3)."""
    return (X[..., :, :, None] * Y[..., None, :, :]).sum(-2)


@device
def _add(a, b):
    return a + b


@device
def _gaussian_terms(g, mean_ptr, prec_ptr, poly_ptr, box_ptr):
    mz, my, mx = tl.load(mean_ptr + 3 * g), tl.load(mean_ptr + 3 * g + 1), tl.load(mean_ptr + 3 * g + 2)
    p00, p01, p02 = tl.load(prec_ptr + 6 * g), tl.load(prec_ptr + 6 * g + 1), tl.load(prec_ptr + 6 * g + 2)
    p11, p12, p22 = tl.load(prec_ptr + 6 * g + 3), tl.load(prec_ptr + 6 * g + 4), tl.load(prec_ptr + 6 * g + 5)
    lz, ly, lx = tl.load(box_ptr + 7 * g), tl.load(box_ptr + 7 * g + 1), tl.load(box_ptr + 7 * g + 2)
    sz, sy, sx = tl.load(box_ptr + 7 * g + 3), tl.load(box_ptr + 7 * g + 4), tl.load(box_ptr + 7 * g + 5)
    return mz, my, mx, p00, p01, p02, p11, p12, p22, tl.load(poly_ptr + 10 * g), lz, ly, lx, sz, sy, sx


@device
def _grid_terms(g, box_ptr, grid_ptr, spacing_ptr):
    """The splat's grid: its offset in the flat output, (ny, nx) and spacing (hz, hy, hx)."""
    b = tl.load(box_ptr + 7 * g + 6)
    offset, ny, nx = tl.load(grid_ptr + 3 * b), tl.load(grid_ptr + 3 * b + 1), tl.load(grid_ptr + 3 * b + 2)
    hz, hy, hx = tl.load(spacing_ptr + 3 * b), tl.load(spacing_ptr + 3 * b + 1), tl.load(spacing_ptr + 3 * b + 2)
    return offset, ny, nx, hz, hy, hx


@device
def _poly_terms(g, poly_ptr):
    bz, by, bx = tl.load(poly_ptr + 10 * g + 1), tl.load(poly_ptr + 10 * g + 2), tl.load(poly_ptr + 10 * g + 3)
    k00, k01, k02 = tl.load(poly_ptr + 10 * g + 4), tl.load(poly_ptr + 10 * g + 5), tl.load(poly_ptr + 10 * g + 6)
    k11, k12, k22 = tl.load(poly_ptr + 10 * g + 7), tl.load(poly_ptr + 10 * g + 8), tl.load(poly_ptr + 10 * g + 9)
    return bz, by, bx, k00, k01, k02, k11, k12, k22


@device
def _voxel_offsets(start, lz, ly, lx, sy, sx, mz, my, mx, hz, hy, hx, offset, ny, nx, BLOCK: tl.constexpr):
    k = start + tl.arange(0, BLOCK)
    iz = lz + k // (sy * sx)
    iy = ly + (k % (sy * sx)) // sx
    ix = lx + k % sx
    dz = (iz.to(tl.float32) + 0.5) * hz - mz
    dy = (iy.to(tl.float32) + 0.5) * hy - my
    dx = (ix.to(tl.float32) + 0.5) * hx - mx
    return k, offset + (iz * ny + iy) * nx + ix, dz, dy, dx


@triton.jit
def _voxelize_fwd(mean_ptr, prec_ptr, poly_ptr, box_ptr, grid_ptr, spacing_ptr, out_ptr, cutoff, POLY: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    mz, my, mx, p00, p01, p02, p11, p12, p22, c0, lz, ly, lx, sz, sy, sx = \
        _gaussian_terms(g, mean_ptr, prec_ptr, poly_ptr, box_ptr)
    offset, ny, nx, hz, hy, hx = _grid_terms(g, box_ptr, grid_ptr, spacing_ptr)
    if POLY:
        bz, by, bx, k00, k01, k02, k11, k12, k22 = _poly_terms(g, poly_ptr)
    nvox = sz * sy * sx
    for start in range(0, nvox, BLOCK):
        k, idx, dz, dy, dx = _voxel_offsets(start, lz, ly, lx, sy, sx, mz, my, mx, hz, hy, hx, offset, ny, nx, BLOCK)
        q = p00 * dz * dz + p11 * dy * dy + p22 * dx * dx + 2 * (p01 * dz * dy + p02 * dz * dx + p12 * dy * dx)
        mask = (k < nvox) & (q < cutoff)
        if POLY:
            poly = (c0 + bz * dz + by * dy + bx * dx + k00 * dz * dz + k11 * dy * dy + k22 * dx * dx
                    + 2 * (k01 * dz * dy + k02 * dz * dx + k12 * dy * dx))
        else:
            poly = c0
        tl.atomic_add(out_ptr + idx, poly * tl.exp(-0.5 * q), mask=mask)


@triton.jit
def _voxelize_bwd(mean_ptr, prec_ptr, poly_ptr, box_ptr, grid_ptr, spacing_ptr, gout_ptr, gmean_ptr, gprec_ptr,
                  gpoly_ptr, cutoff, POLY: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    mz, my, mx, p00, p01, p02, p11, p12, p22, c0, lz, ly, lx, sz, sy, sx = \
        _gaussian_terms(g, mean_ptr, prec_ptr, poly_ptr, box_ptr)
    offset, ny, nx, hz, hy, hx = _grid_terms(g, box_ptr, grid_ptr, spacing_ptr)
    if POLY:
        bz, by, bx, k00, k01, k02, k11, k12, k22 = _poly_terms(g, poly_ptr)
    nvox = sz * sy * sx
    zero = tl.full([BLOCK], 0.0, tl.float32)
    gc0, gmz, gmy, gmx = zero, zero, zero, zero
    gbz, gby, gbx = zero, zero, zero
    gk00, gk01, gk02, gk11, gk12, gk22 = zero, zero, zero, zero, zero, zero
    g00, g01, g02, g11, g12, g22 = zero, zero, zero, zero, zero, zero
    for start in range(0, nvox, BLOCK):
        k, idx, dz, dy, dx = _voxel_offsets(start, lz, ly, lx, sy, sx, mz, my, mx, hz, hy, hx, offset, ny, nx, BLOCK)
        pdz = p00 * dz + p01 * dy + p02 * dx
        pdy = p01 * dz + p11 * dy + p12 * dx
        pdx = p02 * dz + p12 * dy + p22 * dx
        q = dz * pdz + dy * pdy + dx * pdx
        mask = (k < nvox) & (q < cutoff)
        e = tl.where(mask, tl.load(gout_ptr + idx, mask=mask, other=0.0) * tl.exp(-0.5 * q), 0.0)
        gc0 += e
        if POLY:
            kdz = k00 * dz + k01 * dy + k02 * dx
            kdy = k01 * dz + k11 * dy + k12 * dx
            kdx = k02 * dz + k12 * dy + k22 * dx
            pe = (c0 + bz * dz + by * dy + bx * dx + dz * kdz + dy * kdy + dx * kdx) * e
            gbz += e * dz
            gby += e * dy
            gbx += e * dx
            gk00 += e * dz * dz
            gk11 += e * dy * dy
            gk22 += e * dx * dx
            gk01 += 2 * e * dz * dy
            gk02 += 2 * e * dz * dx
            gk12 += 2 * e * dy * dx
            # d poly / d d = b + 2 K d, and d / d p = -d / d d
            gmz -= (bz + 2 * kdz) * e
            gmy -= (by + 2 * kdy) * e
            gmx -= (bx + 2 * kdx) * e
        else:
            pe = c0 * e
        gmz += pe * pdz
        gmy += pe * pdy
        gmx += pe * pdx
        g00 += -0.5 * pe * dz * dz
        g11 += -0.5 * pe * dy * dy
        g22 += -0.5 * pe * dx * dx
        g01 += -pe * dz * dy
        g02 += -pe * dz * dx
        g12 += -pe * dy * dx
    tl.store(gmean_ptr + 3 * g, tl.reduce(gmz, 0, _add))
    tl.store(gmean_ptr + 3 * g + 1, tl.reduce(gmy, 0, _add))
    tl.store(gmean_ptr + 3 * g + 2, tl.reduce(gmx, 0, _add))
    tl.store(gprec_ptr + 6 * g, tl.reduce(g00, 0, _add))
    tl.store(gprec_ptr + 6 * g + 1, tl.reduce(g01, 0, _add))
    tl.store(gprec_ptr + 6 * g + 2, tl.reduce(g02, 0, _add))
    tl.store(gprec_ptr + 6 * g + 3, tl.reduce(g11, 0, _add))
    tl.store(gprec_ptr + 6 * g + 4, tl.reduce(g12, 0, _add))
    tl.store(gprec_ptr + 6 * g + 5, tl.reduce(g22, 0, _add))
    tl.store(gpoly_ptr + 10 * g, tl.reduce(gc0, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 1, tl.reduce(gbz, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 2, tl.reduce(gby, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 3, tl.reduce(gbx, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 4, tl.reduce(gk00, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 5, tl.reduce(gk01, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 6, tl.reduce(gk02, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 7, tl.reduce(gk11, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 8, tl.reduce(gk12, 0, _add))
    tl.store(gpoly_ptr + 10 * g + 9, tl.reduce(gk22, 0, _add))


class _Voxelize(torch.autograd.Function):
    """Sum of (c + b^T d + d^T K d) exp(-1/2 d^T P d) over voxel centres d = x - mean, on a batch
    of 3D grids stored one after another in a flat buffer of `total` voxels.

    P is given as its upper triangle (N, 6), poly as (c, b (3), upper triangle of K (6)) (N, 10).
    Each splat only visits the voxels in its box (lo (3), size (3), grid index) (N, 7), and only
    those with d^T P d < cutoff. Grid b starts at grid[b, 0] in the buffer, has (ny, nx) =
    grid[b, 1:] and spacing[b] (3). Without `poly`, b and K are ignored (and get no gradient).
    With `fp_fusion`, the compiler may fuse multiplies and adds (FMA): faster, rounded differently.
    """

    @staticmethod
    def forward(ctx, means, prec6, poly, box, grid, spacing, total, cutoff, use_poly, fp_fusion):
        out = torch.zeros(total, device=means.device, dtype=torch.float32)
        # enable_fp_fusion is a launch option, not a kernel parameter, so type checkers don't know it.
        _voxelize_fwd[(len(means),)](means, prec6, poly, box, grid, spacing, out, cutoff, POLY=use_poly, BLOCK=BLOCK,
                                     enable_fp_fusion=fp_fusion)  # pyright: ignore[reportCallIssue]
        ctx.save_for_backward(means, prec6, poly, box, grid, spacing)
        ctx.args = cutoff, use_poly, fp_fusion
        return out

    @staticmethod
    def backward(ctx, gout):
        means, prec6, poly, box, grid, spacing = ctx.saved_tensors
        cutoff, use_poly, fp_fusion = ctx.args
        gmean, gprec, gpoly = torch.empty_like(means), torch.empty_like(prec6), torch.zeros_like(poly)
        _voxelize_bwd[(len(means),)](means, prec6, poly, box, grid, spacing, gout.contiguous(), gmean, gprec, gpoly,
                                     cutoff, POLY=use_poly, BLOCK=BLOCK,
                                     enable_fp_fusion=fp_fusion)  # pyright: ignore[reportCallIssue]
        return gmean, gprec, gpoly, None, None, None, None, None, None, None


def voxelize_batch(means, A, coef, batch, shapes, spacings, box=True, truncate=3.0, order=2, fp_fusion=True):
    """Evaluate the (unclamped) sums of the splats on a batch of grids, differentiably, in d = 2 or
    3 dimensions; return them flattened and concatenated (see `unflatten`).

    Splat i belongs to grid batch[i] (N,), which has shape shapes[batch[i]] and spacing
    spacings[batch[i]] (mm); shapes (ints) and spacings are (B, d), as tensors or nested sequences
    (pass tensors on the device when calling this repeatedly with many grids: converting long lists
    takes time). `means` (N, d), `A` (N, d, d) the frames and
    `coef` (N, n_coefficients(d)) the coefficients (c, b, upper triangle of H) in them. With `box`,
    each voxel holds the sum's mean over the voxel instead of the value at its centre. Splats are
    cut off at `truncate` Mahalanobis distance. If all b and H are 0, pass order=0 to skip them.
    With `fp_fusion`, the kernels may fuse multiplies and adds (FMA), as Triton did by default until
    3.10.
    """
    d = means.shape[-1]
    spacings = torch.as_tensor(spacings, dtype=torch.float32, device=means.device).reshape(-1, d)
    spacing = spacings[batch]                            # per splat
    cov = mm(A, A.mT)
    scale = torch.ones(len(A), 1, device=A.device)
    if box:
        det = torch.linalg.det(cov)
        cov = cov + torch.diag_embed(spacing ** 2 / 12)
        scale = torch.sqrt(det / torch.linalg.det(cov))[:, None]
    prec = torch.linalg.inv(cov)
    W = mm(A.mT, prec)                                   # A^-1 without the box
    c, b, h = coef.split([1, d, n_upper(d)], -1)
    H = sym(h, d)
    K = mm(mm(W.mT, H), W)
    c0 = c - (H * mm(W, A)).sum((-2, -1))[:, None]       # tr(H) without the box
    lin = (W * b[:, :, None]).sum(1)

    shapes = torch.as_tensor(shapes, dtype=torch.long, device=means.device).reshape(-1, d)
    with torch.no_grad():
        n = shapes[batch]
        ext = truncate * torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1))
        lo = torch.ceil((means - ext) / spacing - 0.5).long().clamp_min(0)
        size = (torch.minimum(torch.floor((means + ext) / spacing - 0.5).long(), n - 1) - lo + 1).clamp_min(0)
    if d == 2:   # lift to slabs of one voxel (of thickness 1), with the splats centred in them and flat
        means = F.pad(means, (1, 0), value=0.5)
        prec = F.pad(prec, (1, 0, 1, 0)) + torch.diag(torch.tensor([1.0, 0.0, 0.0], device=prec.device))
        K, lin = F.pad(K, (1, 0, 1, 0)), F.pad(lin, (1, 0))
        lo, size = F.pad(lo, (1, 0)), F.pad(size, (1, 0), value=1)
        spacings = F.pad(spacings, (1, 0), value=1.0)
        shapes = F.pad(shapes, (1, 0), value=1)
    sizes = shapes.prod(1)
    grid = torch.stack([torch.cumsum(sizes, 0) - sizes, shapes[:, 1], shapes[:, 2]], -1)   # offset, ny, nx
    U = upper(3)
    poly = scale * torch.cat([c0, lin, K[:, *U]], -1)
    return _Voxelize.apply(means.contiguous(), prec[:, *U].contiguous(), poly.contiguous(),
                           torch.cat([lo, size, batch[:, None]], -1).int().contiguous(),
                           grid.contiguous(), spacings.contiguous(), int(sizes.sum()),
                           truncate ** 2, order > 0, fp_fusion)


def unflatten(flat, shapes):
    """The grids (views) of a flat batch (see `voxelize_batch`) of the given shapes."""
    return [x.view(s) for x, s in zip(flat.split([math.prod(s) for s in shapes]), shapes)]


def voxelize(means, A, coef, shape, spacing, box=True, truncate=3.0, order=2, fp_fusion=True):
    """Evaluate the (unclamped) sum of the splats on one grid of `shape` and `spacing` (mm),
    differentiably, in d = 2 or 3 dimensions; see `voxelize_batch`."""
    batch = torch.zeros(len(means), dtype=torch.long, device=means.device)
    return voxelize_batch(means, A, coef, batch, [shape], spacing, box=box, truncate=truncate,
                          order=order, fp_fusion=fp_fusion).view(tuple(shape))
