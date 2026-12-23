"""Average the fits from all restarts instead of keeping only the lowest-loss one.

Each restart that trains gives one fit j with log posterior L_j (log marginal likelihood plus log
prior, in the units of the original targets). The prediction is the mixture of the fits with weights

    w_j  proportional to  exp(power * (L_j - L_best)),   only fits within ``cutoff`` log units of the best.

power = 1 gives plain evidence weights (the best fit usually takes almost all the weight); the default
0.2 is flatter, so nearby fits also count. Fits trained on different target transforms (for example
standardized and log targets) can be mixed, because L_j includes the transform's Jacobian.

Averaging the restarts tends to give better-calibrated intervals than keeping only the lowest-loss fit,
especially with little data; powers between 0.2 and 0.5 behave similarly.
"""

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import gpytorch
import torch

from ..config import logger
from ..constraints import SoftClamp
from ..kernels import AdditiveGaussianKernel, GaussianKernel, LogScaleKernel
from ..likelihoods import LogGaussianLikelihood
from ..models import GPR
from ..utils.target_transform import TargetTransform
from .eval import evaluate_gp_model
from .narrow_wide_initializer import NarrowWideParameterInitializer
from .trainer import GPTrainer
from .trainer_utils import warn_if_noise_at_lower_bound

_Z95 = 1.959963984540054


class GPEnsemble:
    """Weighted mixture of trained GP fits, possibly on different target transforms.

    Build it with :func:`fit_gp_ensemble` or :meth:`add_trainer_results`, then call :meth:`predict`.
    """

    def __init__(self, power: float = 0.2, cutoff: float = 12.0):
        self.power = power
        self.cutoff = cutoff
        self.members: List[Dict] = []  # model, transform, log_post, loss, run_index

    def add_trainer_results(self, model, results: Sequence[dict], transform: Optional[TargetTransform] = None):
        """Add the distinct fits from ``GPTrainer.train()`` results for ``model`` (trained on transformed targets).

        Fits with the same loss and noise are counted once; fits more than ``cutoff`` log units
        below this model's best fit are dropped.
        """
        transform = transform or _identity_transform(model.train_targets)
        n = model.train_targets.numel()
        ok = [r for r in results if r.get("state_dict") is not None and r.get("loss") is not None]
        ok = [r for r in ok if math.isfinite(r["loss"])]
        if not ok:
            logger.warning("GPEnsemble: no successful runs to add.")
            return self
        best = min(r["loss"] for r in ok)
        seen = set()
        for r in sorted(ok, key=lambda r: r["run_index"]):
            if n * (r["loss"] - best) >= self.cutoff:
                continue
            m = copy.deepcopy(model)
            m.load_state_dict(r["state_dict"])
            noise = float(m.likelihood.noise.reshape(-1)[0])
            key = (round(r["loss"], 5), round(noise**0.1, 2))
            if key in seen:
                continue
            seen.add(key)
            m.eval()
            self.members.append(
                dict(
                    model=m,
                    transform=transform,
                    loss=r["loss"],
                    run_index=r["run_index"],
                    log_post=-n * r["loss"] + transform.log_jacobian,
                )
            )
        return self

    def weights(self) -> torch.Tensor:
        lp = torch.tensor([m["log_post"] for m in self.members], dtype=torch.float64)
        w = torch.exp(self.power * (lp - lp.max()))
        return w / w.sum()

    def _components(self, x):
        out = []
        for m in self.members:
            mean, _, _, std = evaluate_gp_model(m["model"], x)
            out.append((mean.detach().to(torch.float64).reshape(-1), std.detach().to(torch.float64).reshape(-1)))
        return out

    @torch.no_grad()
    def predict(self, x: torch.Tensor, alpha: float = 0.05, iters: int = 60) -> Tuple[torch.Tensor, ...]:
        """Point prediction and central (1 - alpha) interval in original target units.

        Returns ``(mean, lower, upper)``. For standardized targets ``mean`` is the mixture mean;
        for log targets each fit contributes the back-transformed mean of log(y + C) (its median).
        The interval comes from the exact quantiles of the mixture.
        """
        if not self.members:
            raise RuntimeError("GPEnsemble has no members; train and add fits first.")
        w = self.weights()
        comps = self._components(x)
        point = sum(wj * m["transform"].inverse(mu) for wj, m, (mu, _) in zip(w, self.members, comps))
        keep = [i for i in range(len(w)) if w[i] > 1e-4]
        wk = w[keep] / w[keep].sum()
        z = _Z95 if alpha == 0.05 else math.sqrt(2.0) * float(torch.erfinv(torch.tensor(1.0 - alpha)))

        def quantile(p, sign):
            ends = torch.stack(
                [self.members[i]["transform"].inverse(comps[i][0] + sign * z * comps[i][1], safe=False) for i in keep]
            )
            lo, hi = ends.min(0).values, ends.max(0).values
            if len(keep) == 1:
                return lo
            lo, hi = lo - 1e-9 * (1 + lo.abs()), hi + 1e-9 * (1 + hi.abs())
            for _ in range(iters):
                mid = (lo + hi) / 2
                F = 0.0
                for j, i in enumerate(keep):
                    mean, std = comps[i]
                    standardized = (self.members[i]["transform"].cdf_argument(mid) - mean) / std
                    F = F + wk[j] * torch.special.ndtr(standardized)
                lo, hi = torch.where(F < p, mid, lo), torch.where(F < p, hi, mid)
            return (lo + hi) / 2

        return point, quantile(alpha / 2, -1.0), quantile(1 - alpha / 2, 1.0)


def _identity_transform(y):
    t = TargetTransform("standardize")
    t.mean, t.std = 0.0, 1.0
    t.log_jacobian = 0.0
    return t


def build_kernel(kernel: str, num_inputs: int, lengthscale_bounds=(-6.0, 3.0), outputscale_bounds=(-5.0, 4.0)):
    """``"gaussian"``: LogScale(Gaussian ARD). ``"gaussian+additive"``: that plus LogScale(AdditiveGaussian)."""

    def scaled(base):
        return LogScaleKernel(base, outputscale_constraint=SoftClamp(*outputscale_bounds, margin=1e-2))

    def ls():
        return SoftClamp(*lengthscale_bounds, margin=1e-2)

    k = scaled(GaussianKernel(ard_num_dims=num_inputs, lengthscale_constraint=ls()))
    if kernel == "gaussian":
        return k
    if kernel == "gaussian+additive":
        return k + scaled(AdditiveGaussianKernel(ard_num_dims=num_inputs, lengthscale_constraint=ls()))
    raise ValueError(f"kernel must be 'gaussian' or 'gaussian+additive', got {kernel!r}")


def fit_gp_ensemble(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    kernel: str = "gaussian+additive",
    targets: Union[str, Sequence[str]] = "both",
    num_inits: int = 16,
    power: float = 0.2,
    cutoff: float = 12.0,
    seed: Optional[int] = 0,
    noise_bounds: Tuple[float, float] = (-7.0, -1.0),
    initializer_class=NarrowWideParameterInitializer,
    **trainer_kwargs,
) -> GPEnsemble:
    """Train GPs and return the averaged fit (narrow and wide starts, standardized and log targets).

    Args:
        train_x: inputs, ideally scaled to [-1, 1] per input (the start values and bounds assume it).
        train_y: targets in original units.
        kernel: ``"gaussian+additive"`` (default) or ``"gaussian"``.
        targets: ``"standardize"``, ``"log"`` or ``"both"``; with ``"both"`` the ``num_inits`` trainings
            are split equally between the two target options and all fits go into one mixture.
        num_inits: total number of trainings.
        power, cutoff: averaging weights, see :class:`GPEnsemble`.
        noise_bounds: SoftClamp bounds on log10 noise (on standardized targets).
        initializer_class: start rule; default half narrow / half wide starts.
        trainer_kwargs: passed to :class:`GPTrainer` (e.g. ``n_jobs``, ``optimizer_class``).
    """
    kinds = ["standardize", "log"] if targets == "both" else [targets] if isinstance(targets, str) else list(targets)
    if num_inits % len(kinds):
        raise ValueError(f"num_inits={num_inits} must split equally over {kinds}")
    per = num_inits // len(kinds)
    x = train_x.to(torch.float64)
    x = x.unsqueeze(-1) if x.dim() == 1 else x
    y = train_y.reshape(-1).to(torch.float64)
    ens = GPEnsemble(power=power, cutoff=cutoff)
    for kind in kinds:
        tr = TargetTransform(kind).fit(y)
        lik = LogGaussianLikelihood(noise_constraint=SoftClamp(*noise_bounds, margin=1e-2))
        model = GPR(
            x,
            tr.transform(y),
            likelihood=lik,
            mean_module=gpytorch.means.ConstantMean(),
            kernel_module=build_kernel(kernel, x.shape[-1]),
        )
        trainer = GPTrainer(model, num_inits=per, seed=seed, initializer_class=initializer_class, **trainer_kwargs)
        results = trainer.train()
        ens.add_trainer_results(trainer.model, results, tr)
    best = max(ens.members, key=lambda m: m["log_post"])
    warn_if_noise_at_lower_bound(best["model"])
    return ens
