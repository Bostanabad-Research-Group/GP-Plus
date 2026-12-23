import math

import torch

from gpplus.kernels import CosineKernel, PeriodicKernel


def _set(k, role, value):
    raw = getattr(k, f"raw_{role}_constraint").inverse_transform(torch.as_tensor(value, dtype=torch.float64))
    k.initialize(**{f"raw_{role}": raw})


def test_period_value_is_the_period_in_input_units():
    k = PeriodicKernel(ard_num_dims=2).double()
    _set(k, "period", [[-0.5, 0.25]])
    assert torch.allclose(k.period, torch.tensor([[-0.5, 0.25]], dtype=torch.float64))  # stored log10 value
    assert torch.allclose(k.period_value, 10 ** torch.tensor([[-0.5, 0.25]], dtype=torch.float64))
    assert torch.allclose(k.period_value, k.natural("period"))
    lin = CosineKernel(space="linear").double()
    _set(lin, "period", [[0.7]])
    assert torch.allclose(lin.period, lin.period_value)  # linear space: the stored value is the period


def test_periodic_batch_shape_matches_each_member():
    torch.manual_seed(0)
    x1, x2 = torch.rand(5, 2, dtype=torch.float64), torch.rand(4, 2, dtype=torch.float64)
    w = torch.tensor([[[0.3, -0.5]], [[0.0, 0.2]], [[-1.0, 1.0]]], dtype=torch.float64)  # (3, 1, 2)
    rho = torch.tensor([[[-0.2, 0.4]], [[0.1, -0.3]], [[0.0, 0.0]]], dtype=torch.float64)
    kb = PeriodicKernel(ard_num_dims=2, batch_shape=torch.Size([3])).double()
    _set(kb, "lengthscale", w)
    _set(kb, "period", rho)
    K = kb(x1, x2).to_dense()
    assert K.shape == (3, 5, 4)
    for b in range(3):
        k = PeriodicKernel(ard_num_dims=2).double()
        _set(k, "lengthscale", w[b])
        _set(k, "period", rho[b])
        assert torch.allclose(K[b], k(x1, x2).to_dense())
        ref = torch.exp(-2 * ((torch.sin(math.pi * (x1[:, None] - x2[None]) / 10 ** rho[b]) ** 2) * 10 ** w[b]).sum(-1))
        assert torch.allclose(K[b], ref)
    diag = kb(x1, x1, diag=True)
    assert diag.shape == (3, 5) and torch.allclose(diag, torch.ones_like(diag))


def test_cosine_batch_shape_and_true_period():
    x = torch.linspace(0, 1, 6, dtype=torch.float64).reshape(-1, 1)
    kb = CosineKernel(batch_shape=torch.Size([2])).double()
    _set(kb, "period", torch.tensor([[[math.log10(0.5)]], [[0.0]]], dtype=torch.float64))
    K = kb(x, x).to_dense()
    assert K.shape == (2, 6, 6)
    assert torch.allclose(K[0], torch.cos(2 * math.pi * (x - x.T) / 0.5))  # repeats every 0.5
    assert torch.allclose(K[1], torch.cos(2 * math.pi * (x - x.T)))
    shifted = CosineKernel().double()
    _set(shifted, "period", [[math.log10(0.5)]])
    a, b = torch.tensor([[0.1]], dtype=torch.float64), torch.tensor([[0.6]], dtype=torch.float64)
    assert torch.allclose(shifted(a, b).to_dense(), torch.ones(1, 1, dtype=torch.float64))  # one full period apart
