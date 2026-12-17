import logging

import torch

from gpplus.config import configure_logger
from gpplus.constraints import SoftClamp
from gpplus.kernels import GaussianKernel, LogScaleKernel
from gpplus.likelihoods import LogGaussianLikelihood
from gpplus.models import GPR
from gpplus.training.trainer_utils import warn_if_noise_at_lower_bound

configure_logger(logging.ERROR)


def test_noise_lower_bound_warning():
    x = torch.rand(6, 1, dtype=torch.float64)
    lik = LogGaussianLikelihood(noise_constraint=SoftClamp(-7.0, -1.0, margin=1e-2))
    kern = LogScaleKernel(GaussianKernel(ard_num_dims=1, lengthscale_constraint=SoftClamp(-6.0, 3.0)),
                          outputscale_constraint=SoftClamp(-5.0, 4.0))
    m = GPR(x, torch.randn(6, dtype=torch.float64), likelihood=lik, kernel_module=kern)
    m.likelihood.noise_covar.initialize(raw_noise=torch.tensor([-7.0]))
    assert warn_if_noise_at_lower_bound(m)
    m.likelihood.noise_covar.initialize(raw_noise=torch.tensor([-3.0]))
    assert not warn_if_noise_at_lower_bound(m)
