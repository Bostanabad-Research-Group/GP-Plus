"""Start values for GP+ hyperparameters.

Maps parameter names to types (:func:`get_parameter_type`), looks up each hyperparameter's start-value recipe in
:data:`gpplus.config.PARAMETER_DEFAULTS` for the space its kernel stores it in (:func:`get_initialization_config`),
lists hyperparameters without one (:func:`find_missing_defaults`) and draws values (:func:`initialize_parameter`,
methods such as ``normal``, ``uniform``, ``log_normal``, ``log_uniform`` and the projection-matrix methods).
"""

from typing import Any, Dict, Optional

import torch

from ..config import logger
from ..config.parameter_defaults import _log_version, get_parameter_default

# parameter types handled outside the hyperparameter defaults table
_NON_HYPER_TYPES = ("projection_matrix", "weight", "bias", "constant")
# roles that had start values before the defaults table; modules from outside GP+ (e.g. GPyTorch's own kernels)
# get only these from the table, so they start exactly as before
_LEGACY_ROLES = ("lengthscale", "outputscale", "noise", "power")


def _make_generator_for_device(device: torch.device, seed: int) -> torch.Generator:
    """Create a seeded RNG generator on the same device as initialized tensors."""
    generator_device = device if device.type == "cuda" else torch.device("cpu")
    try:
        return torch.Generator(device=generator_device).manual_seed(seed)
    except TypeError:
        # Backward compatibility for torch builds without device argument support.
        return torch.Generator().manual_seed(seed)


def get_parameter_type(name: str, param: torch.Tensor) -> str:
    """Determine parameter type from name/shape."""
    if "projection_matrix" in name:
        return "projection_matrix"
    if "raw_lengthscale" in name:
        return "raw_lengthscale"
    if "raw_outputscale" in name:
        return "raw_outputscale"
    if "raw_noise" in name:
        return "raw_noise"
    if "raw_period" in name:
        return "raw_period"
    if "weight" in name and param.dim() >= 2:
        return "weight"
    if "bias" in name and param.dim() == 1:
        return "bias"
    if "power" in name:
        return "power"
    if "constant" in name:
        return "constant"
    last = name.rpartition(".")[2]
    if last.startswith("raw_"):
        return last  # a hyperparameter of a new kernel, e.g. raw_shift
    return "unknown"


def parameter_role(param_type: str) -> str:
    """``"raw_lengthscale"`` -> ``"lengthscale"`` (the key in ``PARAMETER_DEFAULTS``)."""
    return param_type[4:] if param_type.startswith("raw_") else param_type


def _owner(name: str, model: Optional[torch.nn.Module]):
    if model is None:
        return None
    module_path = name.rpartition(".")[0]
    try:
        return model.get_submodule(module_path) if module_path else model
    except AttributeError:
        return None


def _is_gpplus_module(module) -> bool:
    """A GP+ kernel, likelihood or other module (as opposed to e.g. GPyTorch's own kernels)."""
    return callable(getattr(module, "param_space", None)) or type(module).__module__.startswith("gpplus.")


def lookup_default(name: str, param_type: str, model: Optional[torch.nn.Module]):
    """The ``PARAMETER_DEFAULTS`` entry for a parameter (kernel-specific entry first), or None.

    A parameter of a module from outside GP+ only gets the entries for lengthscale, output scale, noise and power,
    without kernel-specific rows, so such models start as they did before the table."""
    role = parameter_role(param_type)
    owner = _owner(name, model)
    if owner is not None and not _is_gpplus_module(owner):
        return get_parameter_default(role) if role in _LEGACY_ROLES else None
    return get_parameter_default(role, owner)


def parameter_space(name: str, model: Optional[torch.nn.Module]) -> str:
    """``"log10"`` or ``"linear"``: how the module that owns ``name`` stores it (default log10)."""
    if model is None:
        return "log10"
    module_path, _, param_name = name.rpartition(".")
    try:
        module = model.get_submodule(module_path) if module_path else model
    except AttributeError:
        return "log10"
    fn = getattr(module, "param_space", None)
    if not callable(fn):
        return "log10"
    try:
        return fn(parameter_role(param_name))
    except Exception:  # pylint: disable=broad-exception-caught
        return "log10"


def has_default(
    name: str,
    param: torch.Tensor,
    parameter_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    model: Optional[torch.nn.Module] = None,
) -> bool:
    """True if GP+ knows how to start ``name`` (user config, defaults table, or a non-hyperparameter type)."""
    param_type = get_parameter_type(name, param)
    if parameter_configs and param_type in parameter_configs:
        return True
    if param_type in _NON_HYPER_TYPES:
        return True
    return lookup_default(name, param_type, model) is not None


def find_missing_defaults(
    model: torch.nn.Module, parameter_configs: Optional[Dict[str, Dict[str, Any]]] = None
) -> list:
    """Learnable hyperparameters with no start-value recipe.

    Returns one dict per parameter: ``name``, ``role`` (the ``PARAMETER_DEFAULTS`` key to add), ``space``,
    ``shape`` and ``has_constraint``. A GUI can show these and ask for start values and bounds, then call
    :func:`gpplus.config.register_parameter_default` (or pass ``parameter_configs``).
    """
    out = []
    for name, param in model.named_parameters():
        if not param.requires_grad or param.numel() == 0:
            continue
        if ".weight" in name or ".bias" in name:
            continue
        if has_default(name, param, parameter_configs, model):
            continue
        param_type = get_parameter_type(name, param)
        module_path, _, pname = name.rpartition(".")
        module = model.get_submodule(module_path) if module_path else model
        out.append(
            {
                "name": name,
                "role": parameter_role(param_type),
                "space": parameter_space(name, model),
                "shape": tuple(param.shape),
                "has_constraint": getattr(module, f"{pname}_constraint", None) is not None,
            }
        )
    return out


def _projection_matrix_config(name: str, model: Optional[torch.nn.Module]) -> Dict[str, Any]:
    init_type = "orthogonal"
    init_std = 0.1
    if model is not None:
        for module_name, module in model.named_modules():
            param_init_types = getattr(module, "_param_init_types", None)
            if isinstance(param_init_types, dict) and "projection_matrix" in param_init_types:
                if name.startswith(module_name + "."):
                    init_type = param_init_types["projection_matrix"]
                    param_init_params = getattr(module, "_param_init_params", None)
                    if isinstance(param_init_params, dict) and "projection_matrix" in param_init_params:
                        init_std = param_init_params["projection_matrix"]["init_std"]
                    break

    if init_type == "orthogonal":
        return {
            "method": "orthogonal_matrix",
            "gain": init_std,
            "description": "Matrix encoder projection matrix (orthogonal)",
        }
    if init_type == "normal":
        return {
            "method": "normal_matrix",
            "mean": 0.0,
            "std": init_std,
            "description": "Matrix encoder projection matrix (normal)",
        }
    if init_type == "uniform":
        return {
            "method": "uniform_matrix",
            "lower": -init_std,
            "upper": init_std,
            "description": "Matrix encoder projection matrix (uniform)",
        }
    return {
        "method": "orthogonal_matrix",
        "gain": init_std,
        "description": "Matrix encoder projection matrix (default orthogonal)",
    }


def get_initialization_config(
    name: str,
    param: torch.Tensor,
    parameter_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    model: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    """Get initialization configuration by parameter type."""
    param_type = get_parameter_type(name, param)
    parameter_configs = parameter_configs or {}
    if param_type in parameter_configs:
        config = parameter_configs[param_type].copy()
        config["description"] = f"{param_type} parameter (custom config)"
        # "units": "log10" marks numbers given in log10 units; for a linear-space parameter they are drawn
        # in log10 units and mapped with 10**v, so one config works for both spaces.
        if param_type not in _NON_HYPER_TYPES and param_type != "power":
            space = parameter_space(name, model)
            config["space"] = space
            if config.pop("units", None) == "log10" and space == "linear":
                config = _log_version(config)
        return config

    # Hyperparameters: start values from the defaults table (gpplus.config.PARAMETER_DEFAULTS),
    # for the space the owning kernel stores them in (log10 by default, or linear).
    role = parameter_role(param_type)
    entry = None if param_type in _NON_HYPER_TYPES else lookup_default(name, param_type, model)
    if entry is not None:
        space = parameter_space(name, model)
        config = entry.init_config(space)
        config["description"] = f"{role} ({space} space, default)"
        config["space"] = space
        return config
    if param_type == "constant":
        return {
            "method": "normal",
            "mean": 0.0,
            "std": 1.0,
            "description": "Mean constant parameter",
        }
    if param_type == "weight":
        fan_in, fan_out = param.size(1), param.size(0)
        limit = torch.sqrt(torch.tensor(2.0 / (fan_in + fan_out)))
        return {
            "method": "xavier_uniform",
            "limit": limit.item(),
            "description": f"Neural network weight ({fan_in}->{fan_out})",
        }
    if param_type == "bias":
        return {
            "method": "zeros",
            "description": "Neural network bias",
        }
    if param_type == "projection_matrix":
        return _projection_matrix_config(name, model)
    if param_type.startswith("raw_") and _is_gpplus_module(_owner(name, model) or model):
        logger.warning(
            "No default start values for hyperparameter %r (role %r). Add them with "
            "gpplus.config.register_parameter_default(%r, bounds=..., init=...) or pass "
            "parameter_configs={%r: {...}}. Using the old fallback for now.",
            name,
            role,
            role,
            param_type,
        )
    return {
        "method": "orthogonal_matrix",
        "gain": 0.1,
        "description": "Unknown parameter",
        "missing_default": True,
    }


def _generate_normal_samples(sample: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """Generate normal samples using inverse CDF from Sobol samples."""
    z = torch.erfinv(2.0 * sample - 1.0) * torch.sqrt(torch.tensor(2.0, dtype=sample.dtype, device=sample.device))
    return mean + std * z


def initialize_parameter(
    param: torch.Tensor,
    sample: torch.Tensor,
    config: Dict[str, Any],
    seed: int = None,
    name: str = "",
    run_index: int = 0,
) -> None:
    """Initialize a single parameter according to its config."""
    # pylint: disable=broad-exception-caught
    method = config["method"]

    if method == "orthogonal_matrix":
        temp_param = torch.empty_like(param, dtype=param.dtype, device=param.device)
        try:
            generator_seed = (seed + run_index * 1000) if seed is not None else (run_index * 1000)
            torch.nn.init.orthogonal_(
                temp_param,
                gain=config.get("gain", 1.0),
                generator=_make_generator_for_device(temp_param.device, generator_seed),
            )
            if torch.isnan(temp_param).any():
                logger.error("NaN detected in orthogonal initialization for %s", name)
                logger.error("temp_param: %s", temp_param)
                logger.error("param shape: %s, dtype: %s", param.shape, param.dtype)
            param.data = temp_param
            logger.debug("Orthogonal initialization successful for %s with seed %s", name, generator_seed)
        except Exception as e:
            logger.error("Orthogonal initialization failed for %s: %s", name, e)
            torch.nn.init.normal_(temp_param, mean=0.0, std=0.1)
            param.data = temp_param
        return

    if method == "orthogonal":
        torch.nn.init.orthogonal_(param, gain=config.get("gain", 1.0))
        return

    if method == "normal_matrix":
        generator_seed = (seed + run_index * 1000) if seed is not None else (run_index * 1000)
        torch.nn.init.normal_(
            param,
            mean=config.get("mean", 0.0),
            std=config.get("std", 0.1),
            generator=_make_generator_for_device(param.device, generator_seed),
        )
        return

    if method == "uniform_matrix":
        generator_seed = (seed + run_index * 1000) if seed is not None else (run_index * 1000)
        torch.nn.init.uniform_(
            param,
            a=config.get("lower", -0.1),
            b=config.get("upper", 0.1),
            generator=_make_generator_for_device(param.device, generator_seed),
        )
        return

    if method == "xavier_uniform":
        generator_seed = (seed + run_index) if seed is not None else run_index
        g = _make_generator_for_device(param.device, generator_seed)
        torch.nn.init.xavier_uniform_(param, generator=g)
        logger.debug("Initialized weight parameter '%s' with Xavier uniform (seed=%s)", name, generator_seed)
        return

    if method == "uniform":
        lower = config.get("lower", -6.0)
        upper = config.get("upper", 3.0)
        raw_value = lower + (upper - lower) * sample
        param.data = raw_value.to(dtype=param.dtype)
        return

    if method == "normal":
        mean = config.get("mean", -2.0)
        std = config.get("std", 1.5)
        raw_value = _generate_normal_samples(sample, mean, std)
        param.data = raw_value.to(dtype=param.dtype)
        logger.debug("Direct initialization: %s = %s (constraints built into kernel classes)", name, raw_value)
        return

    if method == "log_normal":
        # drawn in log10 units, stored as 10**v (start values for linear-space hyperparameters)
        v = _generate_normal_samples(sample, config.get("mean", -2.0), config.get("std", 1.5))
        param.data = torch.pow(10.0, v).to(dtype=param.dtype)
        return

    if method == "log_uniform":
        lower = config.get("lower", -6.0)
        upper = config.get("upper", 3.0)
        param.data = torch.pow(10.0, lower + (upper - lower) * sample).to(dtype=param.dtype)
        return

    if method == "zeros":
        torch.nn.init.zeros_(param)
        return

    if method == "constant":
        value = config.get("value", 0.0)
        param.data = torch.full_like(param, value, dtype=param.dtype)
        return

    if method == "skip":
        return

    raw_value = 0.1 * (sample * 2 - 1)
    param.data = raw_value.to(dtype=param.dtype)
