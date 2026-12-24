import gpytorch
import pytest
import torch

from gpplus.kernels import (
    ConstantKernel,
    GaussianKernel,
    LinearKernel,
    LogScaleKernel,
    PolynomialKernel,
    RationalQuadraticKernel,
)
from gpplus.likelihoods import LogGaussianLikelihood
from gpplus.models import GPR
from gpplus.training import DefaultParameterInitializer, find_missing_defaults
from gpplus.utils.model_saving import load_kernel, save_kernel

torch.set_default_dtype(torch.float64)


def _dense(k, x1, x2=None):
    return k(x1, x1 if x2 is None else x2).to_dense()


def _psd(K):
    return torch.linalg.eigvalsh(K).min() > -1e-8 * K.abs().max()


def test_linear_matches_formula_and_gpytorch():
    torch.manual_seed(0)
    x = torch.randn(10, 3)
    k = LinearKernel(ard_num_dims=3)
    k.initialize(raw_variance=torch.tensor([[[-0.5, 0.0, 0.3]]]).reshape(1, 3), raw_offset=torch.tensor([[-1.0]]))
    w = 10 ** torch.tensor([-0.5, 0.0, 0.3])
    expected = (x * w) @ x.T + 0.1
    assert torch.allclose(_dense(k, x), expected)
    assert torch.allclose(k(x, diag=True), expected.diagonal())
    ref = gpytorch.kernels.LinearKernel()
    ref.variance = 1.0
    k2 = LinearKernel(offset=False)
    assert torch.allclose(_dense(k2, x), _dense(ref, x))
    assert _psd(_dense(k, x))


def test_polynomial():
    x = torch.randn(12, 2)
    k = PolynomialKernel(power=3, ard_num_dims=2)
    K = _dense(k, x)
    assert torch.allclose(K, (x @ x.T + 1.0) ** 3)  # natural values all 1 at start
    assert torch.allclose(k(x, diag=True), K.diagonal())
    assert _psd(K)
    with pytest.raises(ValueError):
        PolynomialKernel(power=1.5)


def test_rational_quadratic_matches_gpytorch():
    torch.manual_seed(1)
    x = torch.rand(15, 2)
    ls, alpha = torch.tensor([[0.4, 1.2]]), 0.7
    ref = gpytorch.kernels.RQKernel(ard_num_dims=2)
    ref.lengthscale = ls
    ref.alpha = alpha
    k = RationalQuadraticKernel(ard_num_dims=2)
    k.lengthscale = torch.log10(1 / ls**2)
    k.initialize(raw_alpha=torch.log10(torch.tensor([[alpha]])))
    assert torch.allclose(_dense(k, x), _dense(ref, x), atol=1e-8)
    assert torch.allclose(k(x, diag=True), torch.ones(15))


def test_constant_kernel():
    x = torch.rand(5, 2)
    k = ConstantKernel()
    k.initialize(raw_level=torch.tensor([[-1.0]]))
    assert torch.allclose(_dense(k, x, torch.rand(3, 2)), torch.full((5, 3), 0.1))
    assert torch.allclose(k(x, diag=True), torch.full((5,), 0.1))


@pytest.mark.parametrize(
    "make",
    [
        lambda s: LinearKernel(ard_num_dims=2, space=s),
        lambda s: PolynomialKernel(power=2, space=s),
        lambda s: RationalQuadraticKernel(ard_num_dims=2, space=s),
        lambda s: ConstantKernel(space=s),
    ],
)
def test_defaults_both_spaces_and_roundtrip(make, tmp_path):
    x = torch.rand(20, 2)
    for space in ("log10", "linear"):
        k = make(space)
        model = GPR(x, torch.sin(x.sum(1)), likelihood=LogGaussianLikelihood(), kernel_module=LogScaleKernel(k))
        assert find_missing_defaults(model) == []
        init = DefaultParameterInitializer(num_inits=8, seed=0)
        init.setup(model)
        for r in range(8):
            init.initialize(model, r)
            assert torch.isfinite(model.covar_module(x).to_dense()).all()
        k2 = load_kernel(save_kernel(model.covar_module, tmp_path / f"k_{space}.json"))
        assert torch.allclose(model.covar_module(x).to_dense(), k2(x).to_dense())


def test_sum_with_gaussian_is_valid():
    x = torch.rand(15, 2)
    k = LogScaleKernel(GaussianKernel(ard_num_dims=2)) + LinearKernel(ard_num_dims=2) + ConstantKernel()
    assert _psd(_dense(k, x))
