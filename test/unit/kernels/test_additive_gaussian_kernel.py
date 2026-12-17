import torch

from gpplus.kernels import AdditiveGaussianKernel, GaussianKernel, LogScaleKernel


def test_additive_kernel_matches_formula():
    torch.manual_seed(0)
    x1 = torch.rand(5, 3, dtype=torch.float64) * 2 - 1
    x2 = torch.rand(4, 3, dtype=torch.float64) * 2 - 1
    k = AdditiveGaussianKernel(ard_num_dims=3).double()
    with torch.no_grad():
        k.raw_lengthscale.copy_(torch.tensor([[-1.0, 0.0, 1.0]]))
    w = 10.0 ** torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    expected = torch.exp(-((x1[:, None, :] - x2[None, :, :]) ** 2) * w).mean(-1)
    assert torch.allclose(k.forward(x1, x2), expected)
    assert torch.allclose(k.forward(x1, x1, diag=True), torch.ones(5, dtype=torch.float64))
    K = k(x1).to_dense()
    assert torch.allclose(K, K.T) and torch.linalg.eigvalsh(K).min() > -1e-10


def test_sum_with_full_gaussian():
    x = torch.rand(6, 2, dtype=torch.float64)
    k = LogScaleKernel(GaussianKernel(ard_num_dims=2)) + LogScaleKernel(AdditiveGaussianKernel(ard_num_dims=2))
    assert k.double()(x).to_dense().shape == (6, 6)
