"""Kernel Flows term for GP training losses.

The Kernel Flows score of a fitted GP compares how well the model explains all
training points with how well it explains a random half of them:

    rho = 1 - (r_s^T K_ss^{-1} r_s) / (r^T K^{-1} r)

where r = y - m(x) are the residuals from the prior mean, K is the covariance
of the observed targets (kernel plus noise) and s is a random half of the
points. rho is near 0 when half the data already explains the targets as well
as all of it does.

Here rho is averaged over a fixed set of halves drawn once from a seeded
generator, so the loss is the same function at every optimizer step (a new
random half at each call would give L-BFGS a noisy loss), and K includes the
likelihood noise.

rho does not change when the output scale is multiplied by a constant, so it
cannot set the output scale on its own; use it as a small term added to the
marginal likelihood, through ``KernelFlowsRegularizedMLL``:

    loss = -mll / N + kf_weight * rho

It is meant for small data sets (few training points per input), where the marginal likelihood
alone can over-fit. Each training run takes about 3 times longer.
"""

from __future__ import annotations

import gpytorch
import torch


def kernel_flows_rho(
    covariance: torch.Tensor,
    residuals: torch.Tensor,
    num_splits: int = 8,
    seed: int = 12345,
    jitter: float = 1e-6,
) -> torch.Tensor:
    """Average Kernel Flows score over ``num_splits`` fixed random halves.

    Args:
        covariance: (N, N) covariance of the observed targets, noise included.
        residuals: (N,) targets minus the prior mean.
        num_splits: Number of random halves to average over.
        seed: Seed of the generator that draws the halves; the same seed gives
            the same halves at every call.
        jitter: Value added to the diagonal before each Cholesky factorization.

    Returns:
        A scalar tensor, differentiable with respect to the covariance and residuals.
    """
    if covariance.dim() != 2 or residuals.dim() != 1:
        raise ValueError("kernel_flows_rho expects a single (N, N) covariance and an (N,) residual vector.")
    n = residuals.shape[0]
    if n < 2:
        raise ValueError("kernel_flows_rho needs at least 2 training points.")
    if num_splits < 1:
        raise ValueError("num_splits must be at least 1.")

    eye = torch.eye(n, dtype=covariance.dtype, device=covariance.device)
    K = covariance + jitter * eye
    r = residuals.reshape(-1, 1)
    chol = torch.linalg.cholesky(K)
    u = (torch.cholesky_solve(r, chol) * r).sum().clamp_min(1e-12)

    gen = torch.Generator().manual_seed(seed)
    half = max(1, n // 2)
    rho = covariance.new_zeros(())
    for _ in range(num_splits):
        idx = torch.randperm(n, generator=gen)[:half].to(covariance.device)
        chol_s = torch.linalg.cholesky(K[idx][:, idx])
        r_s = r[idx]
        v = (torch.cholesky_solve(r_s, chol_s) * r_s).sum()
        rho = rho + (1.0 - v / u)
    return rho / num_splits


class KernelFlowsRegularizedMLL(gpytorch.mlls.ExactMarginalLogLikelihood):
    """Exact marginal log likelihood minus ``kf_weight`` times the Kernel Flows score.

    It is used like ``ExactMarginalLogLikelihood``. The trainer minimizes
    ``-mll(output, y)``, so the loss becomes ``-mll / N + kf_weight * rho``.
    To use it with ``GPTrainer``, pass the class through ``functools.partial``
    so the trainer can still build it from ``(likelihood, model)``::

        from functools import partial
        from gpplus.training import GPTrainer, KernelFlowsRegularizedMLL

        trainer = GPTrainer(model, mll_class=partial(KernelFlowsRegularizedMLL, kf_weight=0.5))

    Args:
        likelihood: The model's Gaussian likelihood.
        model: An exact GP model.
        kf_weight: Weight of the Kernel Flows term (0 gives the plain exact MLL).
        num_splits: Number of fixed random halves averaged in the Kernel Flows score.
        seed: Seed for drawing the halves.
        jitter: Diagonal jitter for the Kernel Flows Cholesky factorizations.
    """

    def __init__(
        self,
        likelihood,
        model,
        kf_weight: float = 0.5,
        num_splits: int = 8,
        seed: int = 12345,
        jitter: float = 1e-6,
    ):
        super().__init__(likelihood, model)
        if kf_weight < 0:
            raise ValueError("kf_weight must be non-negative.")
        self.kf_weight = float(kf_weight)
        self.num_splits = int(num_splits)
        self.seed = int(seed)
        self.jitter = float(jitter)

    def forward(self, function_dist, target, *params, **kwargs):
        res = super().forward(function_dist, target, *params, **kwargs)
        if self.kf_weight == 0:
            return res
        marginal = self.likelihood(function_dist, *params, **kwargs)
        mean = marginal.mean
        if mean.dim() != 1:
            raise ValueError("KernelFlowsRegularizedMLL supports single-output, non-batch models only.")
        cov = marginal.lazy_covariance_matrix.to_dense()
        rho = kernel_flows_rho(cov, target - mean, self.num_splits, self.seed, self.jitter)
        return res - self.kf_weight * rho
