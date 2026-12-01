"""
splats
======

Higher order Gaussian splats and their parametrisation, in d = 2 or 3 dimensions.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def upper(d):
    """Indices (rows, columns) of the upper triangle of a symmetric d x d matrix, row by row."""
    i, j = torch.triu_indices(d, d)
    return i.tolist(), j.tolist()


def n_upper(d):
    return d * (d + 1) // 2


def n_coefficients(d):
    """Number of coefficients (c, b, upper triangle of H) of a splat in d dimensions."""
    return 1 + d + n_upper(d)


def sym(h, d):
    """Symmetric (..., d, d) from its upper triangle (..., d (d + 1) / 2)."""
    index = torch.zeros(d, d, dtype=torch.long)
    index[upper(d)] = torch.arange(n_upper(d))
    index = torch.maximum(index, index.T)
    return h[..., index.flatten().to(h.device)].reshape(*h.shape[:-1], d, d)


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


def order_mask(order, d, device):
    """Mask (n_coefficients(d),) of the coefficients used by polynomials of degree `order`."""
    return torch.tensor([1.0] + [float(order >= 1)] * d + [float(order >= 2)] * n_upper(d), device=device)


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

    def coefficients(self, params):
        """The splats' coefficients: the raw ones, with those unused at this order zeroed."""
        return params["coefficients"] * order_mask(self.order, self.d, self.spacing.device)

    def __call__(self, params):
        """Raw parameters (a dict of means, scales, rotations and coefficients) -> the splats' means
        (..., d), frames (..., d, d) and coefficients."""
        return (params["means"] * self.spacing,
                frame(self.scale(params["scales"]), F.normalize(params["rotations"], dim=-1)),
                self.coefficients(params))
