import logging

import gpytorch
import torch

from gpplus.config import configure_logger
from gpplus.constraints import SoftClamp
from gpplus.kernels import GaussianKernel, LogScaleKernel
from gpplus.likelihoods import LogGaussianLikelihood
from gpplus.models import GPR
from gpplus.training import GPTrainer

configure_logger(logging.ERROR)


def test_torch_lbfgs_records_final_loss():
    torch.manual_seed(1)
    x = torch.rand(15, 2, dtype=torch.float64) * 2 - 1
    y = torch.sin(3 * x[:, 0]) + 0.01 * torch.randn(15, dtype=torch.float64)
    lik = LogGaussianLikelihood(noise_constraint=SoftClamp(-7.0, -1.0, margin=1e-2))
    kern = LogScaleKernel(
        GaussianKernel(ard_num_dims=2, lengthscale_constraint=SoftClamp(-6.0, 3.0)),
        outputscale_constraint=SoftClamp(-5.0, 4.0),
    )
    m = GPR(x, y, likelihood=lik, kernel_module=kern)
    tr = GPTrainer(
        m,
        optimizer_class=torch.optim.LBFGS,
        optimizer_kwargs={"line_search_fn": "strong_wolfe", "max_iter": 500},
        num_inits=2,
        seed=0,
        n_jobs=1,
    )
    res = tr.train()
    m.train()
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(m.likelihood, m)
    with torch.no_grad():
        final = float(-mll(m(x), y))
    best = min(r["loss"] for r in res if r["loss"] is not None)
    assert abs(best - final) < 1e-6  # recorded loss is the loss of the saved parameters
