"""Matern kernel with GP+'s log10 roughness.

``r = sqrt(sum_d 10**w_d (x_d - x'_d)**2)``; ``nu`` is fixed at 0.5, 1.5 or 2.5 and gives the usual closed forms
(see :class:`MaternKernel`). ``raw_lengthscale`` holds ``w`` (log10 by default; ``space="linear"`` stores ``10**w``).
"""

import math

import torch

from ..kernels import UnconstrainedKernel


class MaternKernel(UnconstrainedKernel):
    r"""
    Matern kernel with GP+'s log10 roughness parameterization.

    .. math::

        r = \sqrt{\sum_{d=1}^{D} 10^{\,w_d}\,(x_d - x'_d)^2}, \qquad
        k(\mathbf{x}, \mathbf{x}') =
        \begin{cases}
            e^{-r} & \nu = 1/2 \\
            (1 + \sqrt{3}\,r)\,e^{-\sqrt{3}\,r} & \nu = 3/2 \\
            (1 + \sqrt{5}\,r + \tfrac{5}{3} r^2)\,e^{-\sqrt{5}\,r} & \nu = 5/2
        \end{cases}

    ``lengthscale`` (``w``) is the log10 roughness, as in :class:`~gpplus.kernels.GaussianKernel`
    (``10**w = 1 / l**2`` for GPyTorch's lengthscale ``l``). ``nu`` is fixed (0.5, 1.5 or 2.5):
    smaller ``nu`` gives rougher functions; ``nu -> inf`` is the Gaussian kernel.
    """

    has_lengthscale = True
    is_stationary = True

    def __init__(self, nu: float = 2.5, **kwargs):
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError(f"nu must be 0.5, 1.5 or 2.5, got {nu}")
        super().__init__(**kwargs)
        self.nu = float(nu)
        self._spec_args["nu"] = self.nu

    def forward(self, x1, x2, diag=False, **params):
        scale = self.natural_root("lengthscale", 2.0)  # 10**(w/2)
        r2 = self.covar_dist(x1.mul(scale), x2.mul(scale), ord=2, diag=diag, **params)
        r = r2.clamp_min(1e-30).sqrt()
        a = math.sqrt(2.0 * self.nu) * r
        if self.nu == 0.5:
            poly = 1.0
        elif self.nu == 1.5:
            poly = 1.0 + a
        else:
            poly = 1.0 + a + a.pow(2) / 3.0  # 5/3 r^2 = (sqrt5 r)^2 / 3
        return poly * torch.exp(-a)
