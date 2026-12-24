"""GPyTorch's own kernels inside a GP+ model start as before the defaults table; GP+ kernels use the table."""

import gpytorch
import torch

from gpplus.config import PARAMETER_DEFAULTS
from gpplus.kernels import PeriodicKernel
from gpplus.models import GPR
from gpplus.training.parameter_init_utils import get_initialization_config


def _configs(base_kernel):
    x = torch.rand(10, 2, dtype=torch.float64)
    model = GPR(x, x.sum(1), kernel_module=gpytorch.kernels.ScaleKernel(base_kernel).double())
    return {n: get_initialization_config(n, p, None, model) for n, p in model.named_parameters()}


def test_gpytorch_kernels_keep_the_old_starts():
    cfg = _configs(gpytorch.kernels.PeriodicKernel())
    period = cfg["covar_module.base_kernel.raw_period_length"]
    assert period["method"] == "orthogonal_matrix" and period["gain"] == 0.1  # the fallback, as before
    ls = cfg["covar_module.base_kernel.raw_lengthscale"]
    plain = PARAMETER_DEFAULTS["lengthscale"].init_config("log10")
    assert ls["method"] == plain["method"] and ls["mean"] == plain["mean"]  # not the PeriodicKernel row
    for kernel, name in (
        (gpytorch.kernels.RQKernel(), "raw_alpha"),
        (gpytorch.kernels.LinearKernel(), "raw_variance"),
        (gpytorch.kernels.PolynomialKernel(power=2), "raw_offset"),
    ):
        assert _configs(kernel)[f"covar_module.base_kernel.{name}"]["method"] == "orthogonal_matrix"


def test_gpplus_kernels_use_the_table():
    cfg = _configs(PeriodicKernel(ard_num_dims=2))
    assert cfg["covar_module.base_kernel.raw_period"]["method"] != "orthogonal_matrix"
    row = PARAMETER_DEFAULTS["PeriodicKernel.lengthscale"].init_config("log10")
    assert cfg["covar_module.base_kernel.raw_lengthscale"]["mean"] == row["mean"]
