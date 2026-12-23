import torch

from gpplus.kernels import GaussianKernel, LogScaleKernel, PeriodicKernel
from gpplus.models import GPR
from gpplus.training import NarrowWideParameterInitializer


def _model(kernel):
    torch.manual_seed(0)
    x = torch.rand(12, 2, dtype=torch.float64)
    return GPR(x, torch.sin(3 * x).sum(-1), kernel_module=kernel).double()


def _mid(c):
    return (float(c.lower_bound) + float(c.upper_bound)) / 2


def _tol(c):
    # z ~ N(0, 0.1) through lower + (upper - lower) * sigmoid(z): std about 0.025 * (upper - lower); allow 3 std
    return 0.075 * (float(c.upper_bound) - float(c.lower_bound))


def test_narrow_starts_follow_the_models_own_default_bounds():
    m = _model(LogScaleKernel(GaussianKernel(ard_num_dims=2)))  # GP+'s default bounds
    init = NarrowWideParameterInitializer(num_inits=4, seed=0)
    init.setup(m)  # as GPTrainer does before the runs
    init.initialize(m, 0)  # a narrow run
    k, lik = m.covar_module, m.likelihood.noise_covar
    w = k.base_kernel.raw_lengthscale_constraint.transform(k.base_kernel.raw_lengthscale)
    s = k.raw_outputscale_constraint.transform(k.raw_outputscale)
    n = lik.raw_noise_constraint.transform(lik.raw_noise)
    cw, cs, cn = k.base_kernel.raw_lengthscale_constraint, k.raw_outputscale_constraint, lik.raw_noise_constraint
    assert (_mid(cw), _mid(cs), _mid(cn)) == (-1.0, -0.5, -2.0)  # GP+'s default bounds, as the docstring says
    assert torch.all((w - _mid(cw)).abs() < _tol(cw))
    assert abs(float(s) - _mid(cs)) < _tol(cs)
    assert abs(float(n) - _mid(cn)) < _tol(cn)


def test_narrow_runs_also_start_other_hyperparameters():
    m = _model(LogScaleKernel(PeriodicKernel(ard_num_dims=2)))
    init = NarrowWideParameterInitializer(num_inits=4, seed=0)
    init.setup(m)  # as GPTrainer does before the runs
    periods = []
    for run in (0, 1):  # both narrow
        with torch.no_grad():
            m.covar_module.base_kernel.raw_period.fill_(5.0)  # a stale value from an earlier run
        init.initialize(m, run)
        periods.append(m.covar_module.base_kernel.period.detach().clone())
    for p in periods:
        assert torch.all(p > -1.6) and torch.all(p < 0.6)  # drawn from the period's default start range
    assert not torch.equal(periods[0], periods[1])
