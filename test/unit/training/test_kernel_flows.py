import logging
from functools import partial

import gpytorch
import torch

from gpplus.config import configure_logger
from gpplus.models import GPR
from gpplus.training import GPTrainer, KernelFlowsRegularizedMLL, kernel_flows_rho
from gpplus.training.optimizers import LBFGSScipy

configure_logger(logging.WARNING)


def _model(n=20, d=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, d, generator=g, dtype=torch.float64) * 2 - 1
    y = torch.sin(3 * x[:, 0]) + x[:, 1] ** 2 + 0.05 * torch.randn(n, generator=g, dtype=torch.float64)
    lik = gpytorch.likelihoods.GaussianLikelihood().double()
    return GPR(x, y, lik).double(), x, y


def _reference_rho(K, r, splits=8, seed=12345):
    # Reference implementation: an explicit loop over the random halves.
    n = len(r)
    K = K + 1e-6 * torch.eye(n, dtype=K.dtype)
    L = torch.linalg.cholesky(K)
    u = (torch.cholesky_solve(r[:, None], L)[:, 0] * r).sum()
    g = torch.Generator().manual_seed(seed)
    rho = 0.0
    for _ in range(splits):
        i = torch.randperm(n, generator=g)[: n // 2]
        Ls = torch.linalg.cholesky(K[i][:, i])
        rho = rho + 1 - (torch.cholesky_solve(r[i][:, None], Ls)[:, 0] * r[i]).sum() / u
    return rho / splits


def test_rho_matches_reference_and_is_deterministic():
    g = torch.Generator().manual_seed(1)
    A = torch.randn(15, 15, generator=g, dtype=torch.float64)
    K = A @ A.T + 0.1 * torch.eye(15, dtype=torch.float64)
    r = torch.randn(15, generator=g, dtype=torch.float64)
    a = kernel_flows_rho(K, r)
    b = kernel_flows_rho(K, r)
    assert torch.equal(a, b)
    assert torch.allclose(a, _reference_rho(K, r), atol=1e-10)
    assert 0.0 <= float(a) <= 1.0


def test_zero_weight_equals_exact_mll():
    model, x, y = _model()
    model.train()
    out = model(x)
    exact = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)(out, y)
    kf0 = KernelFlowsRegularizedMLL(model.likelihood, model, kf_weight=0.0)(out, y)
    assert torch.allclose(exact, kf0)


def test_weighted_mll_subtracts_rho_and_has_gradients():
    model, x, y = _model()
    model.train()
    out = model(x)
    exact = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)(out, y)
    marg = model.likelihood(out)
    rho = kernel_flows_rho(marg.covariance_matrix, y - marg.mean)
    val = KernelFlowsRegularizedMLL(model.likelihood, model, kf_weight=0.5)(out, y)
    assert torch.allclose(val, exact - 0.5 * rho)
    (-val).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_trains_with_gptrainer_via_partial():
    model, x, y = _model(n=16)
    trainer = GPTrainer(
        model=model,
        optimizer_class=LBFGSScipy,
        optimizer_kwargs={"max_iter": 200},
        num_inits=2,
        n_jobs=1,
        mll_class=partial(KernelFlowsRegularizedMLL, kf_weight=0.5),
    )
    trainer.train()
    model.eval()
    with torch.no_grad():
        pred = model.likelihood(model(x)).mean
    assert torch.isfinite(pred).all()
