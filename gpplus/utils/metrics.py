"""Accuracy and interval metrics for test predictions.

* :func:`rrmse`: RMSE divided by the standard deviation of the test targets (0 is perfect, 1 is no better than
  predicting the mean).
* :func:`nis`: the interval score of a central ``1 - alpha`` interval (its width plus ``2 / alpha`` times how far
  points fall outside it), averaged and divided by the standard deviation of the test targets. Lower is better.
* :func:`interval_coverage`: the share of test targets inside the interval.
"""

import torch


def rrmse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Relative RMSE: RMSE divided by the standard deviation of the true values."""
    y_true, y_pred = y_true.reshape(-1).to(torch.float64), y_pred.reshape(-1).to(torch.float64)
    return float(torch.sqrt(torch.mean((y_true - y_pred) ** 2)) / y_true.std(correction=0))


def interval_coverage(y_true: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> float:
    """Share of true values inside [lower, upper]."""
    y = y_true.reshape(-1)
    return float(((y >= lower.reshape(-1)) & (y <= upper.reshape(-1))).to(torch.float64).mean())


def nis(y_true: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, alpha: float = 0.05) -> float:
    """Normalized interval score of a central (1 - alpha) interval (lower is better).

    mean( (U - L) + (2/alpha) * (L - y)_+ + (2/alpha) * (y - U)_+ ) / std(y).
    Rewards narrow intervals and penalizes test values that fall outside them.
    """
    y = y_true.reshape(-1).to(torch.float64)
    lo, hi = lower.reshape(-1).to(torch.float64), upper.reshape(-1).to(torch.float64)
    k = 2.0 / alpha
    score = (hi - lo) + k * torch.clamp(lo - y, min=0) + k * torch.clamp(y - hi, min=0)
    return float(score.mean() / y.std(correction=0))
