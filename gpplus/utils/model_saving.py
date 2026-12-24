"""Save and load GP+ kernels, start-value setups and whole model setups as plain JSON.

A *model file* (``.json``) holds the model's structure (kernel tree, mean, likelihood, each hyperparameter's
space and bounds), the start-value setup used for training (``parameter_configs``) and, optionally, the
trained hyperparameter values. It holds no code and no pickles, so it is safe to share and easy to read
or diff. Rebuilding needs only GP+ (plus the module of any custom kernel, see below)::

    import gpplus
    from gpplus.utils.model_saving import save_model, load_model

    save_model(model, "models/periodic_trend.json", initializer=init)   # after training
    model, init = load_model("models/periodic_trend.json", train_x, train_y)

    save_kernel(kernel, "kernels/locally_periodic.json", include_values=False)  # structure only
    kernel = load_kernel("kernels/locally_periodic.json")

Custom kernels
--------------
A kernel defined in your own code is stored by its import path (``"my_kernels:ShiftedRBF"``); the module
must be importable when the file is loaded. GP+ kernels built on :class:`~gpplus.kernels.UnconstrainedKernel`
are saved automatically (their constructor arguments are recorded); for extra constructor arguments add
them to ``self._spec_args`` in ``__init__``. Any other kernel class can implement ``spec_args()``
returning its constructor keyword arguments (children excluded).

Where to keep files: in your project, or the per-user library folder (:func:`library_dir`,
``~/.gpplus/library`` unless ``GPPLUS_HOME`` is set), never inside the installed package.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import gpytorch
import torch

from .. import kernels as gk
from ..config import logger
from ..constraints import SoftClamp

FORMAT_VERSION = 1
PathLike = Union[str, os.PathLike]

# --------------------------------------------------------------------------------------------------------
# registry: short names for classes that can appear in a file
# --------------------------------------------------------------------------------------------------------
_REGISTRY: Dict[str, type] = {}


def register_kernel(cls=None, *, name: Optional[str] = None):
    """Register a kernel (or mean / likelihood) class under a short name, usable as a decorator."""

    def _do(c):
        _REGISTRY[name or c.__name__] = c
        return c

    return _do(cls) if cls is not None else _do


for _c in (
    gk.GaussianKernel,
    gk.AdditiveGaussianKernel,
    gk.PowerExponentialKernel,
    gk.PowerExponentialKernelFixed,
    gk.PeriodicKernel,
    gk.CosineKernel,
    gk.MaternKernel,
    gk.LinearKernel,
    gk.PolynomialKernel,
    gk.RationalQuadraticKernel,
    gk.ConstantKernel,
    gk.LogScaleKernel,
    gk.MVMFKernel,
):
    register_kernel(_c)


def _type_name(obj) -> str:
    cls = type(obj)
    for short, c in _REGISTRY.items():
        if c is cls:
            return short
    return f"{cls.__module__}:{cls.__qualname__}"


def _resolve_type(name: str) -> type:
    if name in _REGISTRY:
        return _REGISTRY[name]
    if ":" in name:
        module, _, qual = name.partition(":")
        obj = importlib.import_module(module)
        for part in qual.split("."):
            obj = getattr(obj, part)
        return obj
    for mod in (gk, gpytorch.kernels, gpytorch.means, gpytorch.likelihoods):
        if hasattr(mod, name):
            return getattr(mod, name)
    raise KeyError(f"Unknown class {name!r}. Register it with gpplus.utils.model_saving.register_kernel.")


# --------------------------------------------------------------------------------------------------------
# constraints
# --------------------------------------------------------------------------------------------------------
def _constraint_to_dict(c) -> Optional[Dict[str, Any]]:
    if c is None:
        return None
    if isinstance(c, SoftClamp):
        return {
            "type": "SoftClamp",
            "lower": float(c.lower_bound),
            "upper": float(c.upper_bound),
            "margin": float(c.margin),
        }
    if isinstance(c, gpytorch.constraints.Interval):  # also GreaterThan / LessThan / Positive
        d = {"type": type(c).__name__}
        lo, hi = float(c.lower_bound), float(c.upper_bound)
        if type(c) is gpytorch.constraints.Interval:
            d.update(lower=lo, upper=hi)
        elif isinstance(c, gpytorch.constraints.GreaterThan) and type(c) is not gpytorch.constraints.Positive:
            d["lower"] = lo
        elif isinstance(c, gpytorch.constraints.LessThan):
            d["upper"] = hi
        return d
    logger.warning("Constraint %s is not saved; the kernel default is used when loading.", type(c).__name__)
    return None


def _constraint_from_dict(d: Optional[Dict[str, Any]]):
    if d is None:
        return None
    t = d["type"]
    if t == "SoftClamp":
        return SoftClamp(d["lower"], d["upper"], margin=d["margin"])
    C = gpytorch.constraints
    if t == "Interval":
        return C.Interval(d["lower"], d["upper"])
    if t == "GreaterThan":
        return C.GreaterThan(d["lower"])
    if t == "LessThan":
        return C.LessThan(d["upper"])
    if t == "Positive":
        return C.Positive()
    raise ValueError(f"Unknown constraint type {t!r}")


def _own_constraints(module) -> Dict[str, Any]:
    """``{role: constraint dict}`` for the raw parameters that belong to ``module`` itself."""
    out = {}
    for pname, _ in module.named_parameters(recurse=False):
        if pname.startswith("raw_"):
            c = getattr(module, f"{pname}_constraint", None)
            d = _constraint_to_dict(c)
            if d is not None:
                out[pname[4:]] = d
    return out


def _frozen(module) -> list:
    params = module.named_parameters(recurse=False)
    return [p[4:] if p.startswith("raw_") else p for p, t in params if not t.requires_grad]


# --------------------------------------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------------------------------------
def _spec_args(k) -> Dict[str, Any]:
    if hasattr(k, "spec_args") and callable(k.spec_args):
        return dict(k.spec_args())
    return dict(getattr(k, "_spec_args", {}))


def _encoder_to_dict(enc) -> Dict[str, Any]:
    from .encoders import MatrixEncoder

    if type(enc) is MatrixEncoder:
        return {
            "type": "MatrixEncoder",
            "args": {
                "input_dim": enc.input_dim,
                "z_dim": enc.z_dim,
                "initialization": enc._param_init_types["projection_matrix"],
                "init_std": enc._param_init_params["projection_matrix"]["init_std"],
                "seed": enc.seed,
            },
        }
    raise NotImplementedError(
        f"Saving a {type(enc).__name__} encoder is not supported yet; save the model's state_dict instead."
    )


def _encoder_from_dict(d):
    from .encoders import MatrixEncoder

    if d["type"] != "MatrixEncoder":
        raise ValueError(f"Unknown encoder {d['type']!r}")
    return MatrixEncoder(**d["args"])


def kernel_to_dict(k: gpytorch.kernels.Kernel) -> Dict[str, Any]:
    """Structure of a kernel tree (no hyperparameter values)."""
    if isinstance(k, gpytorch.kernels.AdditiveKernel):
        return {"type": "Sum", "children": [kernel_to_dict(c) for c in k.kernels]}
    if isinstance(k, gpytorch.kernels.ProductKernel):
        return {"type": "Product", "children": [kernel_to_dict(c) for c in k.kernels]}
    d: Dict[str, Any] = {"type": _type_name(k)}
    if isinstance(k, gk.MVMFKernel):
        cat_enc = k.cat_encoder
        cat_list = [] if cat_enc is None else (list(cat_enc) if isinstance(cat_enc, torch.nn.ModuleList) else [cat_enc])
        d["args"] = {
            "cont_cols": k.cont_cols,
            "cat_cols": k.cat_cols,
            "source_cols": k.source_cols,
            "z_dim": k.z_dim,
            "fix_lengthscale_cat": k.fix_lengthscale_cat,
            "fix_lengthscale_source": k.fix_lengthscale_source,
        }
        d["kernels"] = {
            n: kernel_to_dict(getattr(k, n))
            for n in ("cont_kernel", "cat_kernel", "source_kernel")
            if getattr(k, n, None) is not None
        }
        d["encoders"] = {
            "cat_encoder": [_encoder_to_dict(e) for e in cat_list] or None,
            "source_encoder": None if k.source_encoder is None else _encoder_to_dict(k.source_encoder),
        }
        return d
    d["args"] = _spec_args(k)
    constraints = _own_constraints(k)
    if constraints:
        d["constraints"] = constraints
    frozen = _frozen(k)
    if frozen:
        d["frozen"] = frozen
    if isinstance(k, gk.LogScaleKernel):
        d["base_kernel"] = kernel_to_dict(k.base_kernel)
    elif hasattr(k, "base_kernel") and isinstance(getattr(k, "base_kernel"), gpytorch.kernels.Kernel):
        d["base_kernel"] = kernel_to_dict(k.base_kernel)
    return d


def kernel_from_dict(d: Dict[str, Any]) -> gpytorch.kernels.Kernel:
    t = d["type"]
    if t in ("Sum", "Product"):
        children = [kernel_from_dict(c) for c in d["children"]]
        cls = gpytorch.kernels.AdditiveKernel if t == "Sum" else gpytorch.kernels.ProductKernel
        return cls(*children)
    cls = _resolve_type(t)
    args = dict(d.get("args", {}))
    if cls is gk.MVMFKernel:
        for n, sub in d.get("kernels", {}).items():
            args[n] = kernel_from_dict(sub)
        enc = d.get("encoders", {})
        if enc.get("cat_encoder"):
            encs = [_encoder_from_dict(e) for e in enc["cat_encoder"]]
            args["cat_encoder"] = encs[0] if len(encs) == 1 else encs
        if enc.get("source_encoder"):
            args["source_encoder"] = _encoder_from_dict(enc["source_encoder"])
        return cls(**args)
    for role, cd in d.get("constraints", {}).items():
        args[f"{role}_constraint"] = _constraint_from_dict(cd)
    if "base_kernel" in d:
        args["base_kernel"] = kernel_from_dict(d["base_kernel"])
    k = cls(**args)
    for role in d.get("frozen", []):
        p = getattr(k, f"raw_{role}", None)
        if p is None:
            p = getattr(k, role, None)
        if isinstance(p, torch.nn.Parameter):
            p.requires_grad_(False)
    return k


# --------------------------------------------------------------------------------------------------------
# means and likelihoods
# --------------------------------------------------------------------------------------------------------
def _mean_to_dict(m) -> Dict[str, Any]:
    return {"type": _type_name(m), "args": _spec_args(m)}


def _likelihood_to_dict(lik) -> Dict[str, Any]:
    from ..likelihoods import LogGaussianLikelihood

    if isinstance(lik, LogGaussianLikelihood):
        d = {"type": "LogGaussianLikelihood", "args": {}}
        space = lik.noise_covar.param_space("noise")
        if space != "log10":
            d["args"]["space"] = space
        c = _constraint_to_dict(lik.noise_covar.raw_noise_constraint)
        if c is not None:
            d["constraints"] = {"noise": c}
        return d
    if isinstance(lik, gpytorch.likelihoods.GaussianLikelihood):
        d = {"type": "GaussianLikelihood", "args": {}}
        c = _constraint_to_dict(lik.noise_covar.raw_noise_constraint)
        if c is not None:
            d["constraints"] = {"noise": c}
        return d
    return {"type": _type_name(lik), "args": _spec_args(lik)}


def _likelihood_from_dict(d):
    from ..likelihoods import LogGaussianLikelihood

    args = dict(d.get("args", {}))
    c = d.get("constraints", {}).get("noise")
    if c is not None:
        args["noise_constraint"] = _constraint_from_dict(c)
    if d["type"] == "LogGaussianLikelihood":
        return LogGaussianLikelihood(**args)
    return _resolve_type(d["type"])(**args)


def _mean_from_dict(d):
    return _resolve_type(d["type"])(**d.get("args", {}))


# --------------------------------------------------------------------------------------------------------
# hyperparameter values
# --------------------------------------------------------------------------------------------------------
def _values(module) -> Dict[str, Any]:
    return {n: t.detach().cpu().tolist() for n, t in module.state_dict().items()}


def _load_values(module, values: Dict[str, Any]):
    ref = module.state_dict()
    sd = {n: torch.as_tensor(v, dtype=ref[n].dtype if n in ref else None) for n, v in values.items()}
    module.load_state_dict(sd)


def describe_hyperparameters(model) -> list:
    """One row per learnable hyperparameter: name, role, space, bounds, start recipe (for tables / GUIs)."""
    from ..training.parameter_init_utils import (
        get_initialization_config,
        get_parameter_type,
        has_default,
        parameter_role,
    )

    rows = []
    for name, p in model.named_parameters():
        if ".weight" in name or ".bias" in name:
            continue
        module_path, _, pname = name.rpartition(".")
        module = model.get_submodule(module_path) if module_path else model
        role = parameter_role(get_parameter_type(name, p))
        rows.append(
            {
                "name": name,
                "role": role,
                "space": (module.param_space(role) if callable(getattr(module, "param_space", None)) else "log10"),
                "constraint": _constraint_to_dict(getattr(module, f"{pname}_constraint", None)),
                "init": get_initialization_config(name, p, model=model),
                "trainable": p.requires_grad,
                "has_default": has_default(name, p, model=model),
            }
        )
    return rows


# --------------------------------------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------------------------------------
def library_dir(kind: str = "models") -> Path:
    """Per-user library folder (``$GPPLUS_HOME/library/<kind>`` or ``~/.gpplus/library/<kind>``), created."""
    root = Path(os.environ.get("GPPLUS_HOME", Path.home() / ".gpplus"))
    d = root / "library" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def _resolve_path(path: PathLike, kind: str) -> Path:
    p = Path(path)
    if p.suffix == "" and p.parent == Path("."):
        return library_dir(kind) / f"{p.name}.json"  # bare name -> user library
    return p


def _write(path: Path, data: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


def _read(path: PathLike, kind: str) -> Dict[str, Any]:
    data = json.loads(_resolve_path(path, kind).read_text())
    if data.get("format_version", 1) > FORMAT_VERSION:
        raise ValueError(f"{path} was written by a newer GP+ (format {data['format_version']}).")
    return data


def save_kernel(kernel, path: PathLike, include_values: bool = True, description: str = "") -> Path:
    """Save a kernel's structure (and by default its hyperparameter values). A bare name goes to the library."""
    data = {"format": "gpplus-kernel", "format_version": FORMAT_VERSION, "description": description}
    data["kernel"] = kernel_to_dict(kernel)
    if include_values:
        data["values"] = _values(kernel)
    return _write(_resolve_path(path, "kernels"), data)


def load_kernel(path: PathLike, load_values: bool = True):
    data = _read(path, "kernels")
    k = kernel_from_dict(data["kernel"])
    if load_values and "values" in data:
        _load_values(k, data["values"])
    return k


def save_init_config(parameter_configs: Dict[str, Dict[str, Any]], path: PathLike, description: str = "") -> Path:
    """Save a start-value setup (``parameter_configs`` for an initializer)."""
    data = {"format": "gpplus-init", "format_version": FORMAT_VERSION, "description": description}
    data["parameter_configs"] = parameter_configs
    return _write(_resolve_path(path, "inits"), data)


def load_init_config(path: PathLike) -> Dict[str, Dict[str, Any]]:
    return _read(path, "inits")["parameter_configs"]


def _initializer_to_dict(init) -> Optional[Dict[str, Any]]:
    if init is None:
        return None
    d = {
        "type": type(init).__name__,
        "num_inits": init.num_inits,
        "seed": init.seed,
        "parameter_configs": getattr(init, "parameter_configs", {}),
    }
    if hasattr(init, "num_narrow"):
        d["num_narrow"] = init.num_narrow
    return d


def build_initializer(d: Optional[Dict[str, Any]]):
    if not d:
        return None
    from ..training import DefaultParameterInitializer

    known = {"DefaultParameterInitializer": DefaultParameterInitializer}
    try:
        from ..training import NarrowWideParameterInitializer
    except ImportError:
        NarrowWideParameterInitializer = None
    if NarrowWideParameterInitializer is not None:
        known["NarrowWideParameterInitializer"] = NarrowWideParameterInitializer
    elif d["type"] == "NarrowWideParameterInitializer":
        logger.warning("NarrowWideParameterInitializer is not available in this GP+ version; returning None.")
        return None
    cls = known.get(d["type"])
    if cls is None:
        logger.warning("Initializer %s is not known; returning None.", d["type"])
        return None
    kw = {"num_inits": d["num_inits"], "seed": d.get("seed"), "parameter_configs": d.get("parameter_configs")}
    if "num_narrow" in d:
        kw["num_narrow"] = d["num_narrow"]
    return cls(**kw)


def model_to_dict(model, initializer=None, include_values: bool = True) -> Dict[str, Any]:
    data = {
        "format": "gpplus-model",
        "format_version": FORMAT_VERSION,
        "model": _type_name(model),
        "kernel": kernel_to_dict(model.covar_module),
        "mean": _mean_to_dict(model.mean_module),
        "likelihood": _likelihood_to_dict(model.likelihood),
        "initializer": _initializer_to_dict(initializer),
    }
    if include_values:
        data["values"] = _values(model)
    return data


def save_model(
    model,
    path: PathLike,
    initializer=None,
    include_values: bool = True,
    description: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a GPR's structure, start-value setup and (by default) trained values. Training data is not saved.

    A bare name (``"my_model"``) is saved to the user library (:func:`library_dir`).
    """
    data = model_to_dict(model, initializer=initializer, include_values=include_values)
    data["description"] = description
    data["metadata"] = metadata or {}
    return _write(_resolve_path(path, "models"), data)


def load_model(
    path: PathLike, train_x: torch.Tensor, train_y: torch.Tensor, load_values: bool = True
) -> Tuple[Any, Any]:
    """Rebuild a saved model on new (or the same) training data. Returns ``(model, initializer_or_None)``."""
    from ..models import GPR

    data = _read(path, "models")
    model_cls = _resolve_type(data["model"]) if data.get("model", "GPR") not in ("GPR",) else GPR
    model = model_cls(
        train_x,
        train_y,
        likelihood=_likelihood_from_dict(data["likelihood"]),
        mean_module=_mean_from_dict(data["mean"]),
        kernel_module=kernel_from_dict(data["kernel"]),
    )
    if load_values and "values" in data:
        _load_values(model, data["values"])
    return model, build_initializer(data.get("initializer"))


def list_library(kind: str = "models") -> list:
    return sorted(p.stem for p in library_dir(kind).glob("*.json"))


register_kernel(gpytorch.means.ConstantMean)
register_kernel(gpytorch.means.ZeroMean)
