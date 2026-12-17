import math

import torch

from ..kernels import UnconstrainedKernel


def _pairwise_diff(x1, x2, diag):
    """(..., n, m, D) differences, or (..., n, D) on the diagonal."""
    if diag:
        return x1 - x2
    return x1.unsqueeze(-2) - x2.unsqueeze(-3)


class PeriodicKernel(UnconstrainedKernel):
    r"""
    Periodic kernel with GP+'s log10 parameterization.

    .. math::

        k(\mathbf{x}, \mathbf{x}') = \exp\!\Big(-2 \sum_{d=1}^{D} 10^{\,w_d}\,
        \sin^2\!\Big(\frac{\pi (x_d - x'_d)}{10^{\,\rho_d}}\Big)\Big)

    * ``lengthscale`` (``w``): log10 roughness, as in :class:`~gpplus.kernels.GaussianKernel`.
      ``10**w = 1 / l`` for GPyTorch's PeriodicKernel lengthscale ``l`` (it divides sin^2 by ``l``, not ``l**2``).
    * ``period`` (``rho``): log10 period, in the units of the (scaled) inputs.

    Both have one value per input with ``ard_num_dims=D``, or one shared value otherwise. With
    ``space="linear"`` (or ``space={"period": "linear"}``) the stored values are ``10**w`` and the
    period itself, with matching default bounds and start values.

    Default bounds and start values come from ``gpplus.config.PARAMETER_DEFAULTS["period"]``:
    period between ``10**-3`` and ``10**2``, starts drawn uniformly in log10 between -1.5 and 0.5
    (periods 0.03 to 3, sized for inputs scaled to about [0, 1]).

    >>> k = gpplus.kernels.LogScaleKernel(gpplus.kernels.PeriodicKernel())
    >>> k = LogScaleKernel(GaussianKernel(ard_num_dims=3) * PeriodicKernel(active_dims=[0]))  # locally periodic
    """

    has_lengthscale = True
    is_stationary = True
    extra_hyperparameters = ("period",)

    def __init__(self, period_constraint=None, period_prior=None, **kwargs):
        super().__init__(**kwargs)
        num_dims = 1 if self.ard_num_dims is None else self.ard_num_dims
        self._register_hyperparameter("period", num_dims, constraint=period_constraint, prior=period_prior)

    @property
    def period(self):
        """Period in its own space (log10 value by default)."""
        return self.hyperparameter("period")

    @period.setter
    def period(self, value):
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_period)
        self.initialize(raw_period=self.raw_period_constraint.inverse_transform(value))

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        if last_dim_is_batch:
            raise NotImplementedError("PeriodicKernel does not support last_dim_is_batch=True.")
        rough = self.natural("lengthscale").reshape(-1)  # (D,) or (1,)
        period = self.natural("period").reshape(-1)
        diff = _pairwise_diff(x1, x2, diag)
        s = torch.sin(math.pi * diff / period).pow(2)
        return torch.exp(-2.0 * (s * rough).sum(-1))


class CosineKernel(UnconstrainedKernel):
    r"""
    Cosine kernel, one factor per input:

    .. math::

        k(\mathbf{x}, \mathbf{x}') = \prod_{d=1}^{D} \cos\!\Big(\frac{2\pi (x_d - x'_d)}{10^{\,\rho_d}}\Big)

    ``period`` (``rho``) is the log10 period. Each factor is a valid covariance
    (``cos(a - b) = cos a cos b + sin a sin b``), so the product is too. Note that ``cos`` of a
    *distance* over several inputs (GPyTorch's form with D > 1) is not always a valid covariance.
    """

    has_lengthscale = False
    is_stationary = True
    extra_hyperparameters = ("period",)

    def __init__(self, period_constraint=None, period_prior=None, **kwargs):
        super().__init__(**kwargs)
        num_dims = 1 if self.ard_num_dims is None else self.ard_num_dims
        self._register_hyperparameter("period", num_dims, constraint=period_constraint, prior=period_prior)

    @property
    def period(self):
        return self.hyperparameter("period")

    @period.setter
    def period(self, value):
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_period)
        self.initialize(raw_period=self.raw_period_constraint.inverse_transform(value))

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        if last_dim_is_batch:
            raise NotImplementedError("CosineKernel does not support last_dim_is_batch=True.")
        period = self.natural("period").reshape(-1)
        diff = _pairwise_diff(x1, x2, diag)
        return torch.cos(2.0 * math.pi * diff / period).prod(-1)
