import math

import torch

from gpplus.utils import interval_coverage, nis, rrmse


def test_metrics():
    y = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    assert rrmse(y, y) == 0.0
    lo, hi = y - 0.5, y + 0.5
    assert interval_coverage(y, lo, hi) == 1.0
    assert math.isclose(nis(y, lo, hi), 1.0 / float(y.std(correction=0)))
    assert nis(y, lo + 1, hi + 1) > nis(y, lo, hi)
