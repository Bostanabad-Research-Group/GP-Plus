"""Gaussian (squared exponential) kernel with GP+'s log10 roughness.

``k(x, x') = exp(-sum_d 10**w_d (x_d - x'_d)**2)``, with ``w`` stored in ``raw_lengthscale`` (one value per input
with ``ard_num_dims``).
"""

# from gpytorch.kernels import Kernel
from ..kernels import UnconstrainedKernel


def postprocess_gaussian(dist_mat):
    return dist_mat.mul_(-1).exp_()


class GaussianKernel(UnconstrainedKernel):
    has_lengthscale = True  # Enable lengthscale functionality
    is_stationary = True  # The kernel is stationary

    def forward(self, x1, x2, diag=False, **params):
        power = 2.0

        scaling_factors = self.natural_root("lengthscale", power)  # 10**(w/2) in log10 space

        x1_ = x1.mul(scaling_factors)
        x2_ = x2.mul(scaling_factors)

        return postprocess_gaussian(self.covar_dist(x1_, x2_, ord=power, diag=diag, **params))
