"""A lengthscale prior that scales with the number of inputs.

:func:`size_based_lengthscale_prior` returns ``NormalPrior(-log10(D), std)`` on GP+'s log10 roughness, so models
with more inputs expect a smoother dependence on each input. Optional; pass it as ``lengthscale_prior``.
"""

import math

from gpytorch.priors import NormalPrior


def size_based_lengthscale_prior(num_inputs: int, std: float = 1.0) -> NormalPrior:
    """Normal prior on log10 roughness w (k = exp(-10**w d^2), inputs on [-1, 1]) centred on -log10(num_inputs).

    More inputs -> expect smoother dependence on each one; trained roughness often falls near
    -log10(D). The prior can help when only the lowest-loss fit is kept, and matters less once restarts
    are averaged (:class:`gpplus.training.GPEnsemble`), so it is an option, not a default.
    Its pull fades as the number of points grows, because the training loss is divided by N.

    Example:
        >>> GaussianKernel(ard_num_dims=D, lengthscale_prior=size_based_lengthscale_prior(D))
    """
    return NormalPrior(-math.log10(max(1, int(num_inputs))), std)
