import logging
import math

import torch

from gpplus.config import configure_logger
from gpplus.constraints import SoftClamp
from gpplus.kernels import GaussianKernel, LogScaleKernel
from gpplus.likelihoods import LogGaussianLikelihood
from gpplus.models import GPR
from gpplus.priors import size_based_lengthscale_prior
from gpplus.training import GPEnsemble, NarrowWideParameterInitializer, build_kernel, fit_gp_ensemble
from gpplus.training.trainer_utils import warn_if_noise_at_lower_bound
from gpplus.utils import TargetTransform, rrmse

configure_logger(logging.ERROR)
torch.set_default_dtype(torch.float64)


def test_build_kernel_variants():
    assert isinstance(build_kernel("gaussian", 2), LogScaleKernel)
    k = build_kernel("gaussian+additive", 2)
    x = torch.rand(6, 2)
    assert k(x).to_dense().shape == (6, 6)


def _model(x, y):
    lik = LogGaussianLikelihood(noise_constraint=SoftClamp(-7.0, -1.0, margin=1e-2))
    kern = LogScaleKernel(
        GaussianKernel(ard_num_dims=x.shape[-1], lengthscale_constraint=SoftClamp(-6.0, 3.0)),
        outputscale_constraint=SoftClamp(-5.0, 4.0),
    )
    return GPR(x, y, likelihood=lik, kernel_module=kern)


def test_narrow_wide_starts():
    x = torch.rand(10, 2) * 2 - 1
    m = _model(x, torch.randn(10))
    init = NarrowWideParameterInitializer(num_inits=8, seed=3)
    init.setup(m)
    narrow, wide = [], []
    for i in range(8):
        init.initialize(m, i)
        (narrow if i < 4 else wide).append(m.covar_module.base_kernel.lengthscale.detach().clone())
        if i < 4:  # narrow: middle of the bounds
            noise_covar = m.likelihood.noise_covar
            assert abs(float(noise_covar.raw_noise_constraint.transform(noise_covar.raw_noise)) + 4) < 1
            assert (m.covar_module.base_kernel.lengthscale + 1.5).abs().max() < 1
    assert torch.stack(wide).std() > torch.stack(narrow).std()
    init.initialize(m, 0)
    a = m.covar_module.base_kernel.raw_lengthscale.detach().clone()
    init.initialize(m, 0)
    assert torch.equal(a, m.covar_module.base_kernel.raw_lengthscale)  # reproducible


def test_target_transform_roundtrip_and_jacobian():
    y = torch.tensor([-2.0, 0.5, 3.0, 10.0, 1.0])
    for kind in ("standardize", "log"):
        t = TargetTransform(kind).fit(y)
        assert torch.allclose(t.inverse(t.transform(y), safe=False), y)
        z = t.transform(y)
        assert abs(float(z.mean())) < 1e-12 and abs(float(z.std(correction=0)) - 1) < 1e-12
        eps = 1e-6  # numerical Jacobian
        jac = torch.log((t.transform(y + eps) - t.transform(y - eps)) / (2 * eps)).sum()
        assert math.isclose(float(jac), t.log_jacobian, rel_tol=1e-5)


def test_single_member_interval_is_gaussian_interval():
    ens = GPEnsemble()
    x = torch.rand(8, 1)
    y = torch.sin(4 * x[:, 0])
    t = TargetTransform("standardize").fit(y)
    m = _model(x, t.transform(y))
    ens.add_trainer_results(m, [{"run_index": 0, "loss": 1.0, "state_dict": m.state_dict()}], t)
    xs = torch.rand(5, 1)
    mean, lo, hi = ens.predict(xs)
    from gpplus.training import evaluate_gp_model

    mu, _, _, sd = evaluate_gp_model(ens.members[0]["model"], xs)
    assert torch.allclose(mean, t.inverse(mu))
    assert torch.allclose(hi, t.inverse(mu + 1.959963984540054 * sd), atol=1e-8)


def test_fit_gp_ensemble_end_to_end():
    torch.manual_seed(0)
    f = lambda x: torch.sin(3 * x[:, 0]) + 0.5 * x[:, 1] ** 2  # noqa: E731
    x = torch.rand(20, 2) * 2 - 1
    y = f(x) + 0.01 * torch.randn(20)
    xt = torch.rand(200, 2) * 2 - 1
    ens = fit_gp_ensemble(x, y, num_inits=8, n_jobs=1)
    assert {m["transform"].kind for m in ens.members} <= {"standardize", "log"} and ens.members
    assert math.isclose(float(ens.weights().sum()), 1.0)
    mean, lo, hi = ens.predict(xt)
    assert torch.isfinite(mean).all() and (lo <= mean + 1e-9).all() and (mean <= hi + 1e-9).all()
    assert rrmse(f(xt), mean) < 0.3


def test_noise_warning_and_prior():
    x = torch.rand(6, 1)
    m = _model(x, torch.randn(6))
    m.likelihood.noise_covar.initialize(raw_noise=torch.tensor([-7.0]))
    assert warn_if_noise_at_lower_bound(m)
    m.likelihood.noise_covar.initialize(raw_noise=torch.tensor([-3.0]))
    assert not warn_if_noise_at_lower_bound(m)
    assert math.isclose(float(size_based_lengthscale_prior(10).loc), -1.0)
