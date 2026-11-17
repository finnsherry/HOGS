"""
splats
======

Higher order Gaussian splats and their parametrisation, in d = 2 or 3 dimensions.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hogs.voxelizer import n_coefficients, n_upper, sym, upper


def fields(d):
    """Names and sizes of the raw parameters of a splat in d dimensions."""
    return {"means": d, "scales": d, "rotations": {2: 2, 3: 4}[d], "coefficients": n_coefficients(d)}


def quat_to_rotmat(q):
    w, a, b, c = q.unbind(-1)
    return torch.stack([
        1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b),
        2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a),
        2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def complex_to_rotmat(z):
    c, s = z.unbind(-1)
    return torch.stack([c, -s, s, c], -1).reshape(*z.shape[:-1], 2, 2)


def frame(scales, rotations):
    """A = R(r) diag(scales), with r unit quaternions (3D) or unit complex numbers (2D)."""
    rotmat = quat_to_rotmat if scales.shape[-1] == 3 else complex_to_rotmat
    return rotmat(rotations) * scales[..., None, :]


def regauge(A, coef, Q):
    """The same splats in the frames A Q: (A Q, coefficients with b -> Q^T b, H -> Q^T H Q)."""
    d = A.shape[-1]
    c, b, h = coef.split([1, d, n_upper(d)], -1)
    H = Q.mT @ sym(h) @ Q
    return A @ Q, torch.cat([c, (Q.mT @ b[..., None])[..., 0], H[..., *upper(d)]], -1)


def order_mask(order, d, device):
    """Mask (n_coefficients(d),) of the coefficients used by polynomials of degree `order`."""
    return torch.tensor([1.0] + [float(order >= 1)] * d + [float(order >= 2)] * n_upper(d), device=device)


def split_raw(raw, d):
    """Raw splat parameters (..., n) in d dimensions -> a dict of them by field (views)."""
    f = fields(d)
    return dict(zip(f, raw.split(list(f.values()), -1)))


def join_raw(params):
    """The inverse of `split_raw`."""
    return torch.cat(list(params.values()), -1)


@dataclass
class Decoder:
    """Raw parameters -> splats, with what stays fixed during a fit. `spacing` is (d,), or (N, d):
    one per splat, for a batch of grids."""
    spacing: torch.Tensor
    sigma_min: float
    sigma_max: float
    order: int

    @property
    def d(self):
        return self.spacing.shape[-1]

    def scale(self, raw):
        """Splat scales (mm) from raw ones."""
        return self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(raw)

    def raw_scale(self, sigma):
        t = ((sigma - self.sigma_min) / (self.sigma_max - self.sigma_min)).clamp(1e-3, 1 - 1e-3)
        return torch.log(t / (1 - t))

    def __call__(self, raw):
        """Raw parameters (..., n) -> the splats' means (..., d), frames (..., d, d) and coefficients."""
        p = split_raw(raw, self.d)
        return (p["means"] * self.spacing, frame(self.scale(p["scales"]), F.normalize(p["rotations"], dim=-1)),
                p["coefficients"] * order_mask(self.order, self.d, raw.device))
