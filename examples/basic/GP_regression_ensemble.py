"""Averaged restarts, both target options and the additive kernel in one call.

python examples/basic/GP_regression_ensemble.py
"""

import torch

from gpplus.training import fit_gp_ensemble
from gpplus.utils import interval_coverage, nis, rrmse


def f(x):  # 4 inputs on [-1, 1]
    return torch.exp(x[:, 0]) + torch.sin(3 * x[:, 1]) + x[:, 2] * x[:, 3]


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.rand(20, 4, dtype=torch.float64) * 2 - 1  # 5 points per input
    y = f(x) + 0.01 * torch.randn(20, dtype=torch.float64)
    x_test = torch.rand(2000, 4, dtype=torch.float64) * 2 - 1

    # 16 trainings: 8 on standardized targets + 8 on log targets, each 4 narrow + 4 wide starts,
    # Gaussian + additive kernel, fits averaged with power 0.2.
    ens = fit_gp_ensemble(x, y, kernel="gaussian+additive", targets="both", num_inits=16)
    mean, lower, upper = ens.predict(x_test)  # 95% interval

    y_test = f(x_test)
    print(f"{len(ens.members)} fits in the average")
    print(
        f"RRMSE {rrmse(y_test, mean):.3f}   NIS {nis(y_test, lower, upper):.3f}   "
        f"coverage {interval_coverage(y_test, lower, upper):.2f}"
    )
