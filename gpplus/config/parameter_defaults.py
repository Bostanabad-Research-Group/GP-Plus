"""Default bounds and start values for every GP+ hyperparameter, in one table.

Each hyperparameter has a *role* (``"lengthscale"``, ``"period"``, ``"outputscale"``, ``"noise"``, ...)
and is stored in one of two *spaces*:

* ``"log10"`` (GP+'s default): the stored value is ``v`` and the model uses ``10**v``.
* ``"linear"`` (GPyTorch-style, no transform): the stored value is the positive quantity itself.

The same role keeps the same meaning in both spaces, so a kernel's formula does not change: only how the
optimizer sees the parameter (and therefore the default constraint and start values) does.

Bounds are written once, in log10 units. In linear space the bounds are ``10**lower`` and ``10**upper``,
and the start values are drawn in log10 units and then mapped with ``10**v`` (method ``"log_normal"`` /
``"log_uniform"``), so restarts still cover several orders of magnitude.

Adding a hyperparameter (for a new kernel) is one call::

    from gpplus.config import register_parameter_default
    register_parameter_default("shift", bounds=(-3, 1), init={"method": "uniform", "lower": -2, "upper": 0})

Hyperparameters with no entry here (and no user config) are reported by
:func:`gpplus.training.find_missing_defaults`, so a GUI or script can ask for start values and bounds.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

SPACES = ("log10", "linear")


@dataclass
class ParameterDefault:
    """Bounds and start-value recipe for one hyperparameter role.

    Args:
        bounds: (lower, upper) in log10 units of the quantity (for ``log_only`` roles: in the stored units).
        init: start-value config for log10 space (an ``initialize_parameter`` config dict).
        linear_init: start-value config for linear space. Default: the log10 recipe, drawn in log10 units
            and mapped with ``10**v``.
        log_only: the role has no log/linear choice (e.g. the power of a power-exponential kernel, which is
            already a plain number in [1, 2]).
        description: shown in tables and GUI prompts.
    """

    bounds: Tuple[float, float]
    init: Dict[str, Any]
    linear_init: Optional[Dict[str, Any]] = None
    log_only: bool = False
    margin: float = 1e-2
    description: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def init_config(self, space: str = "log10") -> Dict[str, Any]:
        check_space(space)
        if space == "log10" or self.log_only:
            return copy.deepcopy(self.init)
        if self.linear_init is not None:
            return copy.deepcopy(self.linear_init)
        return _log_version(self.init)

    def bounds_in(self, space: str = "log10") -> Tuple[float, float]:
        check_space(space)
        lo, hi = self.bounds
        if space == "linear" and not self.log_only:
            return 10.0**lo, 10.0**hi
        return float(lo), float(hi)

    def constraint(self, space: str = "log10"):
        """A fresh constraint for this role in this space (SoftClamp: identity inside, soft tails)."""
        from ..constraints import SoftClamp

        lo, hi = self.bounds_in(space)
        if space == "linear" and not self.log_only:
            # margin scaled to the lower bound, so tiny positive values keep an identity core
            return SoftClamp(lower_bound=lo, upper_bound=hi, margin=lo)
        return SoftClamp(lower_bound=lo, upper_bound=hi, margin=self.margin)


def _log_version(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    method = cfg.get("method")
    if method == "normal":
        cfg["method"] = "log_normal"
    elif method == "uniform":
        cfg["method"] = "log_uniform"
    elif method == "constant":
        cfg["value"] = 10.0 ** cfg.get("value", 0.0)
    return cfg


# Built-in roles. Values match GP+'s long-standing defaults, so log10 models train exactly as before.
PARAMETER_DEFAULTS: Dict[str, ParameterDefault] = {
    "lengthscale": ParameterDefault(
        bounds=(-5.0, 3.0),
        init={"method": "normal", "mean": -2.0, "std": 2.0},
        description="Roughness 10**w of a stationary kernel (k = exp(-10**w d^2) for the Gaussian kernel)",
    ),
    "period": ParameterDefault(
        bounds=(-3.0, 2.0),
        init={"method": "uniform", "lower": -1.5, "upper": 0.5},
        description="Period p of a periodic or cosine kernel, in (scaled) input units",
    ),
    # Kernel-specific entries ("<KernelClass>.<role>") win over the plain role.
    "PeriodicKernel.lengthscale": ParameterDefault(
        bounds=(-3.0, 3.0),
        init={"method": "normal", "mean": 0.0, "std": 1.0},
        description="Roughness 10**w of a periodic kernel (weight of sin^2); near 1 so the period can be learned",
    ),
    "variance": ParameterDefault(
        bounds=(-5.0, 3.0),
        init={"method": "normal", "mean": -1.0, "std": 1.0},
        description="Slope variance 10**v of a linear or polynomial kernel (one per input with ARD)",
    ),
    "offset": ParameterDefault(
        bounds=(-6.0, 2.0),
        init={"method": "normal", "mean": -2.0, "std": 1.0},
        description="Constant 10**c added inside a linear or polynomial kernel (intercept variance)",
    ),
    "alpha": ParameterDefault(
        bounds=(-2.0, 3.0),
        init={"method": "uniform", "lower": -1.0, "upper": 1.0},
        description="Shape 10**a of a rational quadratic kernel (large: close to the Gaussian kernel)",
    ),
    "level": ParameterDefault(
        bounds=(-6.0, 3.0),
        init={"method": "normal", "mean": -2.0, "std": 1.0},
        description="Value 10**l of a constant kernel",
    ),
    "outputscale": ParameterDefault(
        bounds=(-5.0, 4.0),
        init={"method": "normal", "mean": -2.0, "std": 0.5},
        description="Output scale (signal variance) sigma^2",
    ),
    "noise": ParameterDefault(
        bounds=(-7.0, 3.0),
        init={"method": "uniform", "lower": -7.0, "upper": -1.0},
        description="Noise variance of the likelihood",
    ),
    "power": ParameterDefault(
        bounds=(1.0, 2.0),
        init={"method": "uniform", "lower": 1.0, "upper": 2.0},
        log_only=True,
        description="Power of a learned power-exponential kernel (plain number in [1, 2])",
    ),
}


def check_space(space: str) -> str:
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}, got {space!r}")
    return space


def register_parameter_default(
    role: str,
    bounds: Tuple[float, float],
    init: Dict[str, Any],
    linear_init: Optional[Dict[str, Any]] = None,
    log_only: bool = False,
    description: str = "",
    overwrite: bool = False,
) -> ParameterDefault:
    """Add (or with ``overwrite=True`` replace) the defaults for a hyperparameter role."""
    if role in PARAMETER_DEFAULTS and not overwrite:
        raise ValueError(f"Defaults for {role!r} already exist; pass overwrite=True to replace them.")
    entry = ParameterDefault(
        bounds=tuple(bounds), init=dict(init), linear_init=linear_init, log_only=log_only, description=description
    )
    PARAMETER_DEFAULTS[role] = entry
    return entry


def get_parameter_default(role: str, owner=None) -> Optional[ParameterDefault]:
    """Entry for ``role``; ``owner`` (a module or class) first tries ``"<ClassName>.<role>"`` up its bases."""
    if owner is not None:
        cls = owner if isinstance(owner, type) else type(owner)
        for c in cls.__mro__:
            key = f"{c.__name__}.{role}"
            if key in PARAMETER_DEFAULTS:
                return PARAMETER_DEFAULTS[key]
    return PARAMETER_DEFAULTS.get(role)


def default_constraint(role: str, space: str = "log10", owner=None):
    entry = get_parameter_default(role, owner)
    if entry is None:
        raise KeyError(
            f"No default bounds for hyperparameter {role!r}. Pass a constraint explicitly or call "
            "gpplus.config.register_parameter_default."
        )
    return entry.constraint(space)


def defaults_table() -> Dict[str, Dict[str, Any]]:
    """Plain-dict view of the table (both spaces), e.g. for a GUI or for printing."""
    out = {}
    for role, d in PARAMETER_DEFAULTS.items():
        out[role] = {
            "description": d.description,
            "log10": {"bounds": d.bounds_in("log10"), "init": d.init_config("log10")},
        }
        if not d.log_only:
            out[role]["linear"] = {"bounds": d.bounds_in("linear"), "init": d.init_config("linear")}
    return out


# --- converting between spaces --------------------------------------------------------------------------
def to_natural(value: torch.Tensor, space: str) -> torch.Tensor:
    """Stored (constrained) value -> the positive quantity the formula uses."""
    return torch.pow(10.0, value) if space == "log10" else value


def natural_root(value: torch.Tensor, space: str, p: float) -> torch.Tensor:
    """``natural ** (1/p)`` computed without leaving log space when possible."""
    if space == "log10":
        return torch.pow(10.0, value / p)
    return value.clamp_min(0.0).pow(1.0 / p)


def resolve_spaces(space, roles) -> Dict[str, str]:
    """``space`` may be a string (all roles) or a dict role -> space (missing roles: log10)."""
    roles = list(roles)
    if space is None:
        return {r: "log10" for r in roles}
    if isinstance(space, str):
        check_space(space)
        return {r: space for r in roles}
    if isinstance(space, dict):
        unknown = set(space) - set(roles)
        if unknown:
            raise ValueError(f"space has entries for unknown hyperparameters {sorted(unknown)}; known: {roles}")
        return {r: check_space(space.get(r, "log10")) for r in roles}
    raise TypeError(f"space must be a str or dict, got {type(space).__name__}")
