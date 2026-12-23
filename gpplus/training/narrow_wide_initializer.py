from typing import Any, Dict, Optional

import torch

from ..constraints import SoftClamp
from .parameter_initializer import DefaultParameterInitializer

# Start values are log10 values (lengthscale = log10 roughness, k = exp(-10**w d^2)).
WIDE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "raw_lengthscale": {"method": "normal", "mean": -1.5, "std": 2.0},
    "raw_noise": {"method": "normal", "mean": -4.0, "std": 0.2},
    "raw_outputscale": {"method": "normal", "mean": -2.0, "std": 0.3},
    "constant": {"method": "normal", "mean": 0.0, "std": 0.1},
}
_HYPER_KEYS = ("raw_lengthscale", "raw_outputscale", "raw_noise")


def _constraint_of(model, name):
    module_path, _, param_name = name.rpartition(".")
    module = model.get_submodule(module_path) if module_path else model
    return getattr(module, f"{param_name}_constraint", None)


class NarrowWideParameterInitializer(DefaultParameterInitializer):
    """Half narrow starts, half wide starts.

    Narrow starts (the first ``num_narrow`` runs, default half): every hyperparameter starts near
    the middle of its bounds. A draw ``z ~ N(0, 0.1)`` is mapped to ``lower + (upper - lower) * sigmoid(z)``,
    so with lengthscale bounds [-6, 3], outputscale [-5, 4] and noise [-7, -1] the starts are about
    -1.5, -0.5 and -4 (log10), each +/- about 0.2. The mean constant starts at N(0, 0.1).

    Wide starts (the other runs): Sobol draws from ``WIDE_CONFIGS``: lengthscale N(-1.5, 2),
    noise N(-4, 0.2), outputscale N(-2, 0.3), constant N(0, 0.1); draws outside the SoftClamp
    bounds are moved 0.02 inside them.

    The narrow starts find smooth fits reliably; the wide starts reach rough fits the narrow
    starts miss (they matter most for 1D problems).
    """

    def __init__(
        self,
        num_inits: int,
        seed: int = None,
        num_narrow: Optional[int] = None,
        parameter_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        clip_pad: float = 0.02,
    ):
        wide = dict(WIDE_CONFIGS)
        wide.update(parameter_configs or {})
        super().__init__(num_inits=num_inits, seed=seed, parameter_configs=wide)
        self.num_narrow = num_inits // 2 if num_narrow is None else int(num_narrow)
        self.clip_pad = clip_pad

    def initialize(self, model: torch.nn.Module, run_index: int):
        if run_index < self.num_narrow:
            self._initialize_narrow(model, run_index)
        else:
            super().initialize(model, run_index)
            self._clip_into_bounds(model)
        return model

    def _initialize_narrow(self, model, run_index):
        rng = torch.Generator().manual_seed((0 if self.seed is None else int(self.seed)) + int(run_index) * 10007)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                kind = next((k for k in _HYPER_KEYS if k in name), "constant" if "constant" in name else None)
                if kind is None:
                    continue
                z = torch.randn(param.shape, generator=rng, dtype=torch.float64) * 0.1
                c = _constraint_of(model, name)
                if kind != "constant" and isinstance(c, SoftClamp):
                    lo, hi = float(c.lower_bound), float(c.upper_bound)
                    z = lo + (hi - lo) * torch.sigmoid(z)
                param.data.copy_(z.to(dtype=param.dtype, device=param.device))

    def _clip_into_bounds(self, model):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not any(k in name for k in _HYPER_KEYS):
                    continue
                c = _constraint_of(model, name)
                if isinstance(c, SoftClamp):
                    lower, upper = float(c.lower_bound) + self.clip_pad, float(c.upper_bound) - self.clip_pad
                    param.data.clamp_(min=lower, max=upper)
