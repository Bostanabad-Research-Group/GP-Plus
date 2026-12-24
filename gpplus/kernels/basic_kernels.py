r"""Linear, polynomial, rational quadratic and constant kernels with GP+'s log10 parameterization.

Every positive hyperparameter is stored as a log10 value by default (the kernel uses ``10**v``), or as the
value itself with ``space="linear"``. Default bounds and start values are in
``gpplus.config.PARAMETER_DEFAULTS`` (roles ``variance``, ``offset``, ``alpha``, ``level``).
"""

import torch

from ..kernels import UnconstrainedKernel


def _weighted_dot(x1, x2, weights, diag):
    """sum_d w_d x1_d x2_d, as (..., n, m) or (..., n) on the diagonal."""
    if diag:
        return (x1 * x2 * weights).sum(-1)
    return (x1 * weights) @ x2.transpose(-1, -2)


class LinearKernel(UnconstrainedKernel):
    r"""
    .. math::

        k(\mathbf{x}, \mathbf{x}') = 10^{\,c} + \sum_{d=1}^{D} 10^{\,v_d}\, x_d\, x'_d

    ``variance`` (``v``): log10 slope variance, one per input with ``ard_num_dims=D``. ``offset`` (``c``):
    log10 of a constant added to the kernel (the variance of the intercept); turn it off with
    ``offset=False``. A GP with this kernel is Bayesian linear regression.
    """

    has_lengthscale = False
    is_stationary = False
    extra_hyperparameters = ("variance", "offset")

    def __init__(self, offset: bool = True, variance_constraint=None, offset_constraint=None, **kwargs):
        super().__init__(**kwargs)
        num_dims = 1 if self.ard_num_dims is None else self.ard_num_dims
        self._register_hyperparameter("variance", num_dims, constraint=variance_constraint)
        self.has_offset = bool(offset)
        if self.has_offset:
            self._register_hyperparameter("offset", 1, constraint=offset_constraint)
        if not self.has_offset:
            self._spec_args["offset"] = False

    def _linear_part(self, x1, x2, diag):
        k = _weighted_dot(x1, x2, self.natural("variance").reshape(-1), diag)
        if self.has_offset:
            k = k + self.natural("offset").reshape(())
        return k

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        if last_dim_is_batch:
            raise NotImplementedError(f"{type(self).__name__} does not support last_dim_is_batch=True.")
        return self._linear_part(x1, x2, diag)


class PolynomialKernel(LinearKernel):
    r"""
    .. math::

        k(\mathbf{x}, \mathbf{x}') = \Big(10^{\,c} + \sum_{d=1}^{D} 10^{\,v_d}\, x_d\, x'_d\Big)^{p}

    ``power`` (``p``) is a fixed whole number (default 2). Same hyperparameters as :class:`LinearKernel`.
    """

    def __init__(self, power: int = 2, **kwargs):
        if int(power) != power or power < 1:
            raise ValueError(f"power must be a whole number >= 1, got {power}")
        super().__init__(**kwargs)
        self.power = int(power)
        self._spec_args["power"] = self.power

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        if last_dim_is_batch:
            raise NotImplementedError("PolynomialKernel does not support last_dim_is_batch=True.")
        return self._linear_part(x1, x2, diag).pow(self.power)


class RationalQuadraticKernel(UnconstrainedKernel):
    r"""
    .. math::

        k(\mathbf{x}, \mathbf{x}') = \Big(1 + \frac{r^2}{2\,10^{\,a}}\Big)^{-10^{\,a}}, \qquad
        r^2 = \sum_{d=1}^{D} 10^{\,w_d}\,(x_d - x'_d)^2

    A mixture of Gaussian kernels over many lengthscales. ``lengthscale`` (``w``) is the log10 roughness,
    as in :class:`~gpplus.kernels.GaussianKernel`; ``alpha`` (``a``) is log10 of the mixture shape:
    large alpha approaches the Gaussian kernel.
    """

    has_lengthscale = True
    is_stationary = True
    extra_hyperparameters = ("alpha",)

    def __init__(self, alpha_constraint=None, **kwargs):
        super().__init__(**kwargs)
        self._register_hyperparameter("alpha", 1, constraint=alpha_constraint)

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        if last_dim_is_batch:
            raise NotImplementedError("RationalQuadraticKernel does not support last_dim_is_batch=True.")
        scale = self.natural_root("lengthscale", 2.0)
        r2 = self.covar_dist(x1.mul(scale), x2.mul(scale), ord=2, diag=diag, **params)
        alpha = self.natural("alpha").reshape(())
        return (1.0 + r2 / (2.0 * alpha)).pow(-alpha)


class ConstantKernel(UnconstrainedKernel):
    r"""
    .. math::

        k(\mathbf{x}, \mathbf{x}') = 10^{\,\ell}

    ``level`` (``l``): log10 of a constant covariance (a random constant shift of the whole function).
    Usually added to another kernel: ``LogScaleKernel(GaussianKernel()) + ConstantKernel()``.
    """

    has_lengthscale = False
    is_stationary = True
    extra_hyperparameters = ("level",)

    def __init__(self, level_constraint=None, **kwargs):
        super().__init__(**kwargs)
        self._register_hyperparameter("level", 1, constraint=level_constraint)

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        if last_dim_is_batch:
            raise NotImplementedError("ConstantKernel does not support last_dim_is_batch=True.")
        c = self.natural("level").reshape(())
        shape = (*x1.shape[:-1],) if diag else (*x1.shape[:-1], x2.shape[-2])
        return c * torch.ones(shape, dtype=x1.dtype, device=x1.device)
