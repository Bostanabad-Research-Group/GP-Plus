"""Target transforms with an exact Jacobian.

:class:`TargetTransform` standardizes the targets (``kind="standardize"``) or takes ``log(y + C)`` first
(``kind="log"``, with ``C`` chosen so negative targets are allowed), keeps ``log_jacobian`` so the evidence of
models trained on different transforms can be compared, and maps predictions back with :meth:`~TargetTransform.inverse`.
"""

import math

import torch


class TargetTransform:
    """Target preprocessing with an exact Jacobian, so evidences of models on different targets compare.

    ``kind="standardize"``: z = (y - m) / s.
    ``kind="log"``: z = (log(y + C) - m) / s with C = 3 * std(y) - min(0, min(y)), so negative
    targets are allowed; m and s are the mean and std of log(y + C) on the training targets.

    ``log_jacobian`` is sum_i log |dz_i / dy_i| over the training targets; adding it to a model's log
    marginal likelihood on z gives the log likelihood of the original targets y.
    """

    def __init__(self, kind: str = "standardize"):
        if kind not in ("standardize", "log"):
            raise ValueError(f"kind must be 'standardize' or 'log', got {kind!r}")
        self.kind = kind
        self.shift = 0.0
        self.mean = 0.0
        self.std = 1.0
        self.t_lo = self.t_hi = 0.0
        self.log_jacobian = 0.0

    def _t(self, y):
        return torch.log(torch.clamp(y + self.shift, min=1e-300)) if self.kind == "log" else y

    def fit(self, y: torch.Tensor) -> "TargetTransform":
        y = y.reshape(-1).to(torch.float64)
        if self.kind == "log":
            sd = float(y.std(correction=0)) or 1.0
            self.shift = 3.0 * sd - min(0.0, float(y.min()))
        t = self._t(y)
        self.mean, self.std = float(t.mean()), float(t.std(correction=0)) or 1.0
        self.t_lo, self.t_hi = float(t.min()), float(t.max())
        n = y.numel()
        self.log_jacobian = -n * math.log(self.std)
        if self.kind == "log":
            self.log_jacobian -= float(torch.log(torch.clamp(y + self.shift, min=1e-300)).sum())
        return self

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return (self._t(y) - self.mean) / self.std

    def to_t(self, z: torch.Tensor) -> torch.Tensor:
        """Standardized scale -> T(y) scale."""
        return z * self.std + self.mean

    def inverse(self, z: torch.Tensor, safe: bool = True) -> torch.Tensor:
        """z -> y. With ``safe``, a log-target prediction is first clamped to one training range
        beyond the training targets, so exp() cannot blow up far from the data."""
        t = self.to_t(z)
        if self.kind == "standardize":
            return t
        if safe:
            r = max(self.t_hi - self.t_lo, 1e-12)
            t = t.clamp(self.t_lo - r, self.t_hi + r)
        return torch.exp(t.clamp(max=700.0)) - self.shift

    def cdf_argument(self, y: torch.Tensor) -> torch.Tensor:
        """y -> z for the mixture CDF (monotone in y)."""
        return self.transform(y)
