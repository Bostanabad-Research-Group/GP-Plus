"""Additive Gaussian kernel: the average of one-input Gaussian kernels.

``k(x, x') = (1/D) sum_d exp(-10**w_d (x_d - x'_d)**2)``, with one log10 roughness ``w_d`` per input
(``raw_lengthscale``, GP+'s convention as in :class:`~gpplus.kernels.GaussianKernel`). It captures effects of one
input at a time and is usually added to a full Gaussian kernel, each with its own output scale:
``LogScaleKernel(GaussianKernel(ard_num_dims=D)) + LogScaleKernel(AdditiveGaussianKernel(ard_num_dims=D))``.
"""

import torch

from ..kernels import UnconstrainedKernel


class AdditiveGaussianKernel(UnconstrainedKernel):
    r"""
    Additive Gaussian kernel: the average of one-input Gaussian kernels.

    .. math::

        k(\mathbf{x}, \mathbf{x}') = \frac{1}{D} \sum_{d=1}^{D}
        \exp\!\big(-10^{\,w_d}\,(x_d - x'_d)^2\big)

    Each input ``d`` has its own log10 roughness ``w_d`` (the ``lengthscale`` parameter, same
    convention as :class:`~gpplus.kernels.GaussianKernel`). Dividing by ``D`` keeps
    ``k(x, x) = 1``, so a wrapping :class:`~gpplus.kernels.LogScaleKernel` sets the variance.

    The usual use is next to a full Gaussian kernel, so the model is a full interaction
    surface plus one smooth curve per input:

    >>> D = train_x.shape[-1]
    >>> kernel = LogScaleKernel(GaussianKernel(ard_num_dims=D)) + LogScaleKernel(AdditiveGaussianKernel(ard_num_dims=D))

    Each one-input term models effects that act on a single input; it learns them from far
    fewer points than the full Gaussian kernel needs.
    """

    has_lengthscale = True
    is_stationary = True

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        if last_dim_is_batch:
            raise NotImplementedError("AdditiveGaussianKernel does not support last_dim_is_batch=True.")
        if diag:
            return torch.ones(*x1.shape[:-1], dtype=x1.dtype, device=x1.device)
        rough = self.natural("lengthscale").reshape(-1)  # (D,) or (1,)
        d2 = (x1.unsqueeze(-2) - x2.unsqueeze(-3)).pow(2)  # (..., n, m, D)
        return torch.exp(-d2 * rough).mean(-1)
