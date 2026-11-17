"""Differentiable voxelisation of splats: Gaussians times quadratic polynomials, with Triton kernels.

A splat with mean p, frame A (covariance A A^T) and coefficients (c, b, H) in that frame is
    f(x) = (c + b^T y + sum_jk H_jk (y_j y_k - delta_jk)) exp(-|y|^2 / 2),    y = A^-1 (x - p),
see hogs.splats. In world coordinates this is a quadratic in d = x - p times a Gaussian, and this
form survives convolution with the voxel box (approximated by a Gaussian with covariance
D = diag(spacing^2 / 12)) exactly, since y_j g = -d/dy_j g and (y_j y_k - delta_jk) g = d^2/dy_j dy_k g:
with P = (A A^T + D)^-1 and W = A^T P, the convolved profile is
    sqrt(det A A^T / det(A A^T + D)) (c + b^T W d + d^T W^T H W d - tr(H W A)) exp(-d^T P d / 2).

The same holds in 2D, with pixels instead of voxels.

Each splat is one Triton program, which visits the voxels in its bounding box, adds to them
atomically in the forward pass, and sums its gradients (hand-written) in the backward pass. A batch
of grids, each with its own shape and spacing, is rendered in one launch: each splat carries the
index of its grid, and the grids are stored one after another in one flat buffer. The
kernels are 3D; a 2D image is rendered as a slab of one voxel, with every splat centred in it and
flat along it (so d_z = 0, and the z entries of P, b and K are 0 apart from P_zz). The box
correction and everything else is computed in 2D before that lift, so it is exact.
Coordinates are in mm and ordered (z, y, x) (or (y, x)) like the arrays, with the grid's corner at
the origin, so voxel (i, j, k) has its centre at ((i, j, k) + 0.5) * spacing.
"""

import math
import os

import torch
import torch.nn.functional as F
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
import triton
import triton.language as tl

BLOCK = 256


def upper(d):
    """Indices (rows, columns) of the upper triangle of a symmetric d x d matrix, row by row."""
    i, j = torch.triu_indices(d, d)
    return i.tolist(), j.tolist()


def n_upper(d):
    return d * (d + 1) // 2


def n_coefficients(d):
    """Number of coefficients (c, b, upper triangle of H) of a splat in d dimensions."""
    return 1 + d + n_upper(d)


def mm(X, Y):
    """Batched small matrix product, elementwise: the backward of torch's bmm is slow for (N, 3, 3)."""
    return (X[..., :, :, None] * Y[..., None, :, :]).sum(-2)


def sym(h):
    """Symmetric (..., d, d) from its upper triangle (..., d (d + 1) / 2)."""
    d = {3: 2, 6: 3}[h.shape[-1]]
    index = torch.zeros(d, d, dtype=torch.long)
    index[upper(d)] = torch.arange(n_upper(d))
    index = torch.maximum(index, index.T)
    return h[..., index.flatten().to(h.device)].reshape(*h.shape[:-1], d, d)


@triton.jit
def _gaussian_terms(g, mean_ptr, prec_ptr, poly_ptr, box_ptr):
    mz, my, mx = tl.load(mean_ptr + 3 * g), tl.load(mean_ptr + 3 * g + 1), tl.load(mean_ptr + 3 * g + 2)
    p00, p01, p02 = tl.load(prec_ptr + 6 * g), tl.load(prec_ptr + 6 * g + 1), tl.load(prec_ptr + 6 * g + 2)
    p11, p12, p22 = tl.load(prec_ptr + 6 * g + 3), tl.load(prec_ptr + 6 * g + 4), tl.load(prec_ptr + 6 * g + 5)
    lz, ly, lx = tl.load(box_ptr + 7 * g), tl.load(box_ptr + 7 * g + 1), tl.load(box_ptr + 7 * g + 2)
    sz, sy, sx = tl.load(box_ptr + 7 * g + 3), tl.load(box_ptr + 7 * g + 4), tl.load(box_ptr + 7 * g + 5)
    return mz, my, mx, p00, p01, p02, p11, p12, p22, tl.load(poly_ptr + 10 * g), lz, ly, lx, sz, sy, sx


@triton.jit
def _grid_terms(g, box_ptr, grid_ptr, spacing_ptr):
    """The splat's grid: its offset in the flat output, (ny, nx) and spacing (hz, hy, hx)."""
    b = tl.load(box_ptr + 7 * g + 6)
    offset, ny, nx = tl.load(grid_ptr + 3 * b), tl.load(grid_ptr + 3 * b + 1), tl.load(grid_ptr + 3 * b + 2)
    hz, hy, hx = tl.load(spacing_ptr + 3 * b), tl.load(spacing_ptr + 3 * b + 1), tl.load(spacing_ptr + 3 * b + 2)
    return offset, ny, nx, hz, hy, hx


@triton.jit
def _poly_terms(g, poly_ptr):
    bz, by, bx = tl.load(poly_ptr + 10 * g + 1), tl.load(poly_ptr + 10 * g + 2), tl.load(poly_ptr + 10 * g + 3)
    k00, k01, k02 = tl.load(poly_ptr + 10 * g + 4), tl.load(poly_ptr + 10 * g + 5), tl.load(poly_ptr + 10 * g + 6)
    k11, k12, k22 = tl.load(poly_ptr + 10 * g + 7), tl.load(poly_ptr + 10 * g + 8), tl.load(poly_ptr + 10 * g + 9)
    return bz, by, bx, k00, k01, k02, k11, k12, k22


@triton.jit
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
def _voxelize_fwd(mean_ptr, prec_ptr, poly_ptr, box_ptr, grid_ptr, spacing_ptr, out_ptr, cutoff,
                  POLY: tl.constexpr, BLOCK: tl.constexpr):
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
    zero = tl.zeros([BLOCK], tl.float32)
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
    tl.store(gmean_ptr + 3 * g, tl.sum(gmz))
    tl.store(gmean_ptr + 3 * g + 1, tl.sum(gmy))
    tl.store(gmean_ptr + 3 * g + 2, tl.sum(gmx))
    tl.store(gprec_ptr + 6 * g, tl.sum(g00))
    tl.store(gprec_ptr + 6 * g + 1, tl.sum(g01))
    tl.store(gprec_ptr + 6 * g + 2, tl.sum(g02))
    tl.store(gprec_ptr + 6 * g + 3, tl.sum(g11))
    tl.store(gprec_ptr + 6 * g + 4, tl.sum(g12))
    tl.store(gprec_ptr + 6 * g + 5, tl.sum(g22))
    tl.store(gpoly_ptr + 10 * g, tl.sum(gc0))
    tl.store(gpoly_ptr + 10 * g + 1, tl.sum(gbz))
    tl.store(gpoly_ptr + 10 * g + 2, tl.sum(gby))
    tl.store(gpoly_ptr + 10 * g + 3, tl.sum(gbx))
    tl.store(gpoly_ptr + 10 * g + 4, tl.sum(gk00))
    tl.store(gpoly_ptr + 10 * g + 5, tl.sum(gk01))
    tl.store(gpoly_ptr + 10 * g + 6, tl.sum(gk02))
    tl.store(gpoly_ptr + 10 * g + 7, tl.sum(gk11))
    tl.store(gpoly_ptr + 10 * g + 8, tl.sum(gk12))
    tl.store(gpoly_ptr + 10 * g + 9, tl.sum(gk22))


class _Voxelize(torch.autograd.Function):
    """Sum of (c + b^T d + d^T K d) exp(-1/2 d^T P d) over voxel centres d = x - mean, on a batch
    of 3D grids stored one after another in a flat buffer of `total` voxels.

    P is given as its upper triangle (N, 6), poly as (c, b (3), upper triangle of K (6)) (N, 10).
    Each splat only visits the voxels in its box (lo (3), size (3), grid index) (N, 7), and only
    those with d^T P d < cutoff. Grid b starts at grid[b, 0] in the buffer, has (ny, nx) =
    grid[b, 1:] and spacing[b] (3). Without `poly`, b and K are ignored (and get no gradient).
    """

    @staticmethod
    def forward(ctx, means, prec6, poly, box, grid, spacing, total, cutoff, use_poly):
        out = torch.zeros(total, device=means.device, dtype=torch.float32)
        _voxelize_fwd[(len(means),)](means, prec6, poly, box, grid, spacing, out, cutoff, POLY=use_poly, BLOCK=BLOCK)
        ctx.save_for_backward(means, prec6, poly, box, grid, spacing)
        ctx.args = cutoff, use_poly
        return out

    @staticmethod
    def backward(ctx, gout):
        means, prec6, poly, box, grid, spacing = ctx.saved_tensors
        cutoff, use_poly = ctx.args
        gmean, gprec, gpoly = torch.empty_like(means), torch.empty_like(prec6), torch.zeros_like(poly)
        _voxelize_bwd[(len(means),)](means, prec6, poly, box, grid, spacing, gout.contiguous(), gmean, gprec, gpoly,
                                     cutoff, POLY=use_poly, BLOCK=BLOCK)
        return gmean, gprec, gpoly, None, None, None, None, None, None


def voxelize_batch(means, A, coef, batch, shapes, spacings, box=True, truncate=3.0, order=2):
    """Evaluate the (unclamped) sums of the splats on a batch of grids, differentiably, in d = 2 or
    3 dimensions; return them flattened and concatenated (see `unflatten`).

    Splat i belongs to grid batch[i] (N,), which has shape shapes[batch[i]] (d ints) and spacing
    spacings[batch[i]] (mm; spacings is (B, d)). `means` (N, d), `A` (N, d, d) the frames and
    `coef` (N, n_coefficients(d)) the coefficients (c, b, upper triangle of H) in them. With `box`,
    each voxel holds the sum's mean over the voxel instead of the value at its centre. Splats are
    cut off at `truncate` Mahalanobis distance. If all b and H are 0, pass order=0 to skip them.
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
    H = sym(h)
    K = mm(mm(W.mT, H), W)
    c0 = c - (H * mm(W, A)).sum((-2, -1))[:, None]       # tr(H) without the box
    lin = (W * b[:, :, None]).sum(1)

    with torch.no_grad():
        n = torch.tensor(shapes, device=means.device).reshape(-1, d)[batch]
        ext = truncate * torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1))
        lo = torch.ceil((means - ext) / spacing - 0.5).long().clamp_min(0)
        size = (torch.minimum(torch.floor((means + ext) / spacing - 0.5).long(), n - 1) - lo + 1).clamp_min(0)
    grids = [tuple(s) for s in shapes]
    if d == 2:   # lift to slabs of one voxel (of thickness 1), with the splats centred in them and flat
        means = F.pad(means, (1, 0), value=0.5)
        prec = F.pad(prec, (1, 0, 1, 0)) + torch.diag(torch.tensor([1.0, 0.0, 0.0], device=prec.device))
        K, lin = F.pad(K, (1, 0, 1, 0)), F.pad(lin, (1, 0))
        lo, size = F.pad(lo, (1, 0)), F.pad(size, (1, 0), value=1)
        spacings = F.pad(spacings, (1, 0), value=1.0)
        grids = [(1, *s) for s in grids]
    sizes = torch.tensor([math.prod(s) for s in grids], dtype=torch.long)
    offsets = torch.cumsum(sizes, 0) - sizes
    grid = torch.stack([offsets, torch.tensor([s[1] for s in grids]), torch.tensor([s[2] for s in grids])], -1)
    U = upper(3)
    poly = scale * torch.cat([c0, lin, K[:, *U]], -1)
    return _Voxelize.apply(means.contiguous(), prec[:, *U].contiguous(), poly.contiguous(),
                           torch.cat([lo, size, batch[:, None]], -1).int().contiguous(),
                           grid.to(means.device).contiguous(), spacings.contiguous(), int(sizes.sum()),
                           truncate ** 2, order > 0)


def unflatten(flat, shapes):
    """The grids (views) of a flat batch (see `voxelize_batch`) of the given shapes."""
    return [x.view(s) for x, s in zip(flat.split([math.prod(s) for s in shapes]), shapes)]


def voxelize(means, A, coef, shape, spacing, box=True, truncate=3.0, order=2):
    """Evaluate the (unclamped) sum of the splats on one grid of `shape` and `spacing` (mm),
    differentiably, in d = 2 or 3 dimensions; see `voxelize_batch`."""
    batch = torch.zeros(len(means), dtype=torch.long, device=means.device)
    return voxelize_batch(means, A, coef, batch, [shape], spacing, box=box, truncate=truncate,
                          order=order).view(tuple(shape))
