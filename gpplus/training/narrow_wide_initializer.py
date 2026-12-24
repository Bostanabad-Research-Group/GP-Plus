"""Start values in two regimes: narrow and wide.

:class:`NarrowWideParameterInitializer` starts the first ``num_narrow`` restarts (default half) near the middle of
each hyperparameter's own bounds and the rest from wide distributions (``WIDE_CONFIGS``), so a multi-restart
training explores both smooth and rough fits. Use it with ``GPTrainer(initializer_class=...)``; it is the default
initializer of :func:`gpplus.training.fit_gp_ensemble`.
"""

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

    Narrow starts (the first ``num_narrow`` runs, default half): the lengthscale, output scale and noise
    start near the middle of *their own* SoftClamp bounds. A draw ``z ~ N(0, 0.1)`` is mapped to
    ``lower + (upper - lower) * sigmoid(z)``. The mean constant starts at N(0, 0.1). Other hyperparameters
    (for example a period) get GP+'s default start values, as in a wide run.

    The narrow starts therefore depend on the bounds. With the bounds :func:`fit_gp_ensemble` sets
    (lengthscale [-6, 3], output scale [-5, 4], noise [-7, -1]) they are about -1.5, -0.5 and -4 (log10),
    each +/- about 0.2, the starts fit_gp_ensemble uses. With GP+'s default bounds (lengthscale
    [-5, 3], output scale [-5, 4], noise [-7, 3]) they are about -1, -0.5 and -2, so the noise starts near
    1e-2. To get fit_gp_ensemble's starts in your own model, give the noise ``SoftClamp(-7, -1)`` and the
    lengthscale ``SoftClamp(-6, 3)``, or use :func:`fit_gp_ensemble`.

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
        # Default starts first, so hyperparameters not set below (for example a period) are drawn too.
        DefaultParameterInitializer.initialize(self, model, run_index)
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
