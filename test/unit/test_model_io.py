import json
import sys
import textwrap

import pytest
import torch

import gpplus
from gpplus.kernels import CosineKernel, GaussianKernel, LogScaleKernel, MVMFKernel, PeriodicKernel
from gpplus.likelihoods import LogGaussianLikelihood
from gpplus.model_io import (
    library_dir,
    list_library,
    load_init_config,
    load_kernel,
    load_model,
    save_init_config,
    save_kernel,
    save_model,
)
from gpplus.models import GPR
from gpplus.training import DefaultParameterInitializer

try:
    from gpplus.training import NarrowWideParameterInitializer
except ImportError:  # the narrow/wide initializer is not part of this GP+ version
    NarrowWideParameterInitializer = None

torch.set_default_dtype(torch.float64)


def _data(d=2, n=20):
    torch.manual_seed(0)
    x = torch.rand(n, d)
    return x, torch.sin(6 * x[:, 0]) + x[:, -1]


def _randomize(model, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))


def _kernel():
    return LogScaleKernel(GaussianKernel(ard_num_dims=2) * PeriodicKernel(active_dims=[0])) + LogScaleKernel(
        CosineKernel(ard_num_dims=2, space="linear"), space="linear"
    )


def test_model_roundtrip(tmp_path):
    x, y = _data()
    model = GPR(x, y, likelihood=LogGaussianLikelihood(space="linear"), kernel_module=_kernel())
    _randomize(model)
    Init = NarrowWideParameterInitializer or DefaultParameterInitializer
    init = Init(num_inits=8, seed=4)
    path = save_model(model, tmp_path / "m.json", initializer=init, description="test")
    data = json.loads(path.read_text())
    assert data["format"] == "gpplus-model"
    assert data["likelihood"]["args"]["space"] == "linear"

    model2, init2 = load_model(path, x, y)
    assert isinstance(init2, Init) and init2.num_inits == 8
    if NarrowWideParameterInitializer is not None:
        assert init2.num_narrow == 4
    model.eval(), model2.eval()
    with torch.no_grad():
        assert torch.allclose(model.covar_module(x).to_dense(), model2.covar_module(x).to_dense())
        assert torch.allclose(model.likelihood.noise, model2.likelihood.noise)
        assert torch.allclose(model(x).mean, model2(x).mean)
    # structure only
    model3, _ = load_model(path, x, y, load_values=False)
    assert model3.covar_module.kernels[1].param_space("outputscale") == "linear"


def test_kernel_roundtrip_keeps_constraints_and_frozen(tmp_path):
    k = LogScaleKernel(
        GaussianKernel(ard_num_dims=3, lengthscale_constraint=gpplus.constraints.SoftClamp(-3.0, 1.0))
    )
    k.base_kernel.raw_lengthscale.requires_grad_(False)
    path = save_kernel(k, tmp_path / "k.json", include_values=False)
    k2 = load_kernel(path)
    c = k2.base_kernel.raw_lengthscale_constraint
    assert (float(c.lower_bound), float(c.upper_bound)) == (-3.0, 1.0)
    assert not k2.base_kernel.raw_lengthscale.requires_grad
    assert k2.base_kernel.ard_num_dims == 3


def test_mvmf_roundtrip(tmp_path):
    torch.manual_seed(0)
    x = torch.cat([torch.rand(12, 2), torch.randint(0, 3, (12, 1)).double()], dim=1)
    k = LogScaleKernel(MVMFKernel(cont_cols=[0, 1], cat_cols=[2], cont_kernel=PeriodicKernel(ard_num_dims=2)))
    path = save_kernel(k, tmp_path / "mvmf.json")
    k2 = load_kernel(path)
    assert torch.allclose(k(x).to_dense(), k2(x).to_dense())


def test_init_config_roundtrip(tmp_path):
    cfg = {"raw_period": {"method": "uniform", "lower": -1.0, "upper": 0.0}}
    p = save_init_config(cfg, tmp_path / "inits.json")
    assert load_init_config(p) == cfg


def test_library_by_bare_name(tmp_path, monkeypatch):
    monkeypatch.setenv("GPPLUS_HOME", str(tmp_path))
    x, y = _data()
    model = GPR(x, y, kernel_module=_kernel())
    p = save_model(model, "periodic_trend")
    assert p.parent == library_dir("models") and p.parent.is_relative_to(tmp_path)
    assert list_library("models") == ["periodic_trend"]
    model2, _ = load_model("periodic_trend", x, y)
    assert isinstance(model2.covar_module.kernels[0].base_kernel.kernels[1], PeriodicKernel)


def test_custom_kernel_by_import_path(tmp_path, monkeypatch):
    (tmp_path / "my_kernels.py").write_text(
        textwrap.dedent(
            """
            import torch
            from gpplus.kernels import UnconstrainedKernel

            class Shifted(UnconstrainedKernel):
                has_lengthscale = True

                def __init__(self, offset=0.0, **kwargs):
                    super().__init__(**kwargs)
                    self.offset = offset
                    self._spec_args["offset"] = offset

                def forward(self, x1, x2, diag=False, **params):
                    r = self.natural("lengthscale")
                    if diag:
                        return torch.ones(x1.shape[:-1], dtype=x1.dtype)
                    return torch.exp(-r * (x1.unsqueeze(-2) - x2.unsqueeze(-3)).pow(2).sum(-1)) + self.offset
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import my_kernels

    k = LogScaleKernel(my_kernels.Shifted(offset=0.5))
    p = save_kernel(k, tmp_path / "custom.json")
    data = json.loads(p.read_text())
    assert data["kernel"]["base_kernel"]["type"] == "my_kernels:Shifted"
    k2 = load_kernel(p)
    assert k2.base_kernel.offset == 0.5
    sys.modules.pop("my_kernels", None)


def test_newer_format_is_refused(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"format_version": 99, "kernel": {}}))
    with pytest.raises(ValueError, match="newer"):
        load_kernel(p)
