import math

import gpytorch
import pytest
import torch

from gpplus.config import PARAMETER_DEFAULTS, default_constraint, register_parameter_default
from gpplus.constraints import SoftClamp
from gpplus.kernels import (
    AdditiveGaussianKernel,
    CosineKernel,
    GaussianKernel,
    LogScaleKernel,
    MaternKernel,
    PeriodicKernel,
    PowerExponentialKernelFixed,
    UnconstrainedKernel,
)
from gpplus.likelihoods import LogGaussianLikelihood
from gpplus.models import GPR
from gpplus.training import DefaultParameterInitializer, find_missing_defaults, get_initialization_config

try:
    from gpplus.training import NarrowWideParameterInitializer
except ImportError:  # the narrow/wide initializer is not part of this GP+ version
    NarrowWideParameterInitializer = None

_INITIALIZERS = [DefaultParameterInitializer] + (
    [NarrowWideParameterInitializer] if NarrowWideParameterInitializer is not None else []
)

torch.set_default_dtype(torch.float64)


def _dense(k, x1, x2=None):
    return k(x1, x1 if x2 is None else x2).to_dense()


# ---------------------------------------------------------------- periodic / cosine
def test_periodic_matches_gpytorch():
    torch.manual_seed(0)
    x = torch.rand(15, 2)
    ls = torch.tensor([[0.7, 1.3]])  # gpytorch lengthscale
    per = torch.tensor([[0.3, 0.8]])
    ref = gpytorch.kernels.PeriodicKernel(ard_num_dims=2)
    ref.lengthscale = ls
    ref.period_length = per
    k = PeriodicKernel(ard_num_dims=2)
    k.lengthscale = torch.log10(1.0 / ls)  # GPyTorch divides sin^2 by l
    k.period = torch.log10(per)
    assert torch.allclose(_dense(k, x), _dense(ref, x), atol=1e-10)


def test_periodic_is_periodic_and_psd():
    k = PeriodicKernel()
    k.period = math.log10(0.25)
    x = torch.rand(30, 1)
    K = _dense(k, x)
    assert torch.allclose(_dense(k, x, x + 0.25), K, atol=1e-10)
    assert torch.linalg.eigvalsh(K).min() > -1e-8
    assert torch.allclose(k(x, diag=True), torch.ones(30))


def test_cosine_kernel_is_valid_covariance():
    k = CosineKernel(ard_num_dims=2)
    k.period = torch.tensor([[-0.3, 0.1]])
    x = torch.rand(40, 2)
    K = _dense(k, x)
    assert torch.linalg.eigvalsh(K).min() > -1e-8
    assert torch.allclose(k(x, diag=True), torch.ones(40))


def test_periodic_active_dims_and_composition():
    x = torch.rand(10, 3)
    k = LogScaleKernel(GaussianKernel(ard_num_dims=3) * PeriodicKernel(active_dims=[0]))
    K = _dense(k, x)
    assert K.shape == (10, 10)
    assert torch.linalg.eigvalsh(K).min() > -1e-8


# ---------------------------------------------------------------- log10 vs linear space
@pytest.mark.parametrize(
    "make",
    [
        lambda s: GaussianKernel(ard_num_dims=2, space=s),
        lambda s: PowerExponentialKernelFixed(power=1.5, ard_num_dims=2, space=s),
        lambda s: AdditiveGaussianKernel(ard_num_dims=2, space=s),
        lambda s: PeriodicKernel(ard_num_dims=2, space=s),
        lambda s: CosineKernel(ard_num_dims=2, space=s),
        lambda s: MaternKernel(nu=1.5, ard_num_dims=2, space=s),
    ],
)
def test_linear_space_gives_same_kernel(make):
    x = torch.rand(12, 2)
    k_log, k_lin = make("log10"), make("linear")
    for role in ("lengthscale", "period"):
        if hasattr(k_log, f"raw_{role}"):
            v = torch.tensor([[-0.4, 0.2]])
            setattr(k_log, role, v)
            setattr(k_lin, role, 10.0**v)
            assert torch.allclose(k_log.natural(role), k_lin.natural(role))
    assert torch.allclose(_dense(k_log, x), _dense(k_lin, x), atol=1e-10)


def test_space_per_hyperparameter_and_constraints():
    k = PeriodicKernel(space={"period": "linear"})
    assert k.param_space("lengthscale") == "log10"
    assert k.param_space("period") == "linear"
    assert float(k.raw_lengthscale_constraint.upper_bound) == 3.0
    assert float(k.raw_period_constraint.lower_bound) == pytest.approx(1e-3)
    assert float(k.raw_period_constraint.upper_bound) == pytest.approx(1e2)
    with pytest.raises(ValueError):
        GaussianKernel(space={"period": "linear"})  # no period in a Gaussian kernel
    with pytest.raises(ValueError):
        GaussianKernel(space="natural")


def test_outputscale_and_noise_spaces():
    x = torch.rand(8, 1)
    a = LogScaleKernel(GaussianKernel())
    b = LogScaleKernel(GaussianKernel(), space="linear")
    a.outputscale = -0.5
    b.outputscale = 10**-0.5
    assert torch.allclose(_dense(a, x), _dense(b, x))
    lik = LogGaussianLikelihood(space="linear")
    lik.noise = torch.tensor([1e-3])
    assert torch.allclose(lik.noise, torch.tensor([1e-3]))
    nc = lik.noise_covar
    assert torch.allclose(nc.raw_noise_constraint.transform(nc.raw_noise), torch.tensor([1e-3]))


# ---------------------------------------------------------------- defaults and start values
def _model(kernel, lik=None, d=2):
    x = torch.rand(20, d)
    return GPR(x, torch.sin(x.sum(-1)), likelihood=lik or LogGaussianLikelihood(), kernel_module=kernel)


def test_period_has_defaults():
    m = _model(LogScaleKernel(PeriodicKernel(ard_num_dims=2)))
    assert find_missing_defaults(m) == []
    cfg = get_initialization_config(
        "covar_module.base_kernel.raw_period", m.covar_module.base_kernel.raw_period, model=m
    )
    assert cfg["method"] == "uniform" and cfg["space"] == "log10"
    init = DefaultParameterInitializer(num_inits=16, seed=0)
    init.setup(m)
    vals = []
    for r in range(16):
        init.initialize(m, r)
        vals.append(m.covar_module.base_kernel.period.detach().clone())
    vals = torch.cat(vals).flatten()
    assert vals.min() >= -1.5 and vals.max() <= 0.5


@pytest.mark.parametrize("Init", _INITIALIZERS)
def test_linear_space_starts_cover_orders_of_magnitude_inside_bounds(Init):
    k = LogScaleKernel(GaussianKernel(ard_num_dims=2, space="linear"), space="linear")
    m = _model(k, LogGaussianLikelihood(space="linear"))
    init = Init(num_inits=32, seed=1)
    init.setup(m)
    ls, noise = [], []
    for r in range(32):
        init.initialize(m, r)
        ls.append(m.covar_module.base_kernel.lengthscale.detach().clone())
        noise.append(m.likelihood.noise.detach().clone())
    ls = torch.cat(ls).flatten()
    noise = torch.cat(noise).flatten()
    assert ls.min() > 1e-5 and ls.max() < 1e3
    assert noise.min() > 1e-7 and noise.max() < 1e3
    assert torch.log10(ls).std() > 0.3  # spread in log units, not stuck near one value
    if Init is DefaultParameterInitializer:
        assert torch.log10(ls).std() > 1.0


class ShiftKernel(UnconstrainedKernel):
    """A made-up kernel with a hyperparameter GP+ has no defaults for."""

    has_lengthscale = True
    extra_hyperparameters = ("shift",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._register_hyperparameter("shift", 1, constraint=SoftClamp(-2.0, 2.0))

    def forward(self, x1, x2, diag=False, **params):
        r = self.natural("lengthscale")
        d = (x1.unsqueeze(-2) - x2.unsqueeze(-3)).pow(2).sum(-1) if not diag else (x1 - x2).pow(2).sum(-1)
        return torch.exp(-r * d) * 1.0


def test_missing_defaults_are_reported_and_can_be_added():
    m = _model(LogScaleKernel(ShiftKernel()))
    missing = find_missing_defaults(m)
    assert [x["role"] for x in missing] == ["shift"]
    assert missing[0]["has_constraint"]
    with pytest.raises(ValueError, match="shift"):
        DefaultParameterInitializer(num_inits=2, strict=True).setup(m)
    # a user config fills the gap
    assert find_missing_defaults(m, {"raw_shift": {"method": "uniform", "lower": -1, "upper": 1}}) == []
    # or a new table entry
    register_parameter_default("shift", bounds=(-2, 2), init={"method": "uniform", "lower": -1, "upper": 1})
    try:
        assert find_missing_defaults(m) == []
        assert default_constraint("shift").upper_bound == 2
    finally:
        PARAMETER_DEFAULTS.pop("shift")


def test_user_config_in_log10_units_works_for_linear_parameter():
    m = _model(LogScaleKernel(GaussianKernel(space="linear")))
    cfg = get_initialization_config(
        "covar_module.base_kernel.raw_lengthscale",
        m.covar_module.base_kernel.raw_lengthscale,
        parameter_configs={"raw_lengthscale": {"method": "normal", "mean": -1, "std": 0.1, "units": "log10"}},
        model=m,
    )
    assert cfg["method"] == "log_normal" and cfg["mean"] == -1


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_matern_matches_gpytorch(nu):
    torch.manual_seed(1)
    x = torch.rand(15, 3)
    ls = torch.tensor([[0.4, 0.9, 2.0]])
    ref = gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=3)
    ref.lengthscale = ls
    k = MaternKernel(nu=nu, ard_num_dims=3)
    k.lengthscale = torch.log10(1.0 / ls**2)
    assert torch.allclose(_dense(k, x), _dense(ref, x), atol=1e-8)
    assert torch.allclose(k(x, diag=True), torch.ones(15))
    with pytest.raises(ValueError):
        MaternKernel(nu=1.0)
