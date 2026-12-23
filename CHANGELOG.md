# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Warning when `torch.optim.LBFGS` is used without `line_search_fn` (fixed unit steps, 20 iterations by default).
- Warning after `GPTrainer.train` when the trained noise ends at its lower bound: the model then treats the
  data as nearly noise-free and its intervals may be too narrow.
- Metrics in `gpplus.utils`: `rrmse` (RMSE divided by the test targets' standard deviation), `nis` (95% interval
  score divided by the test targets' standard deviation) and `interval_coverage`.
- `GPTrainer(progress=True)`: one console line while training, with a spinner, a bar of how many of the
  `num_inits` restarts have finished and the best loss so far. Works with parallel restarts (only the main
  process writes); prints plain lines instead of redrawing when output goes to a file or pipe. Off by default.
- `gpplus.utils.Spinner` (shows that a block is running, `with Spinner("Fitting"): ...`) and `RestartProgress`.
- `run_parallel_initializations(..., on_result=...)`: called with each run's result as soon as that run finishes.
- `gpplus.kernels.AdditiveGaussianKernel`: average of one-input Gaussian kernels, one log10 roughness per input.
  Meant to be added to the full Gaussian kernel: `LogScale(Gaussian) + LogScale(AdditiveGaussian)`.
- `gpplus.kernels.PeriodicKernel`: exp(-2 sum 10**w_d sin^2(pi (x_d - x'_d) / 10**rho_d)), log10 roughness and
  log10 period (`raw_lengthscale`, `raw_period`). `kernel.period` is the stored value (log10 by default, like
  `kernel.lengthscale`); `kernel.period_value` (or `kernel.natural("period")`) is the period in input units.
- `gpplus.kernels.CosineKernel`: product over inputs of cos(2 pi (x_d - x'_d) / 10**rho_d), a valid covariance
  whose `period` is the true period. (A cosine of a distance over several inputs with pi instead of 2 pi, as in
  GPyTorch's CosineKernel, repeats every 2p and is not always positive definite.)
- `gpplus.kernels.MaternKernel(nu=0.5 | 1.5 | 2.5)` with GP+'s log10 roughness.
- `gpplus.kernels.LinearKernel` (10**c + sum 10**v_d x_d x'_d), `PolynomialKernel(power=p)` (that to the power
  p), `RationalQuadraticKernel` (log10 roughness and log10 alpha) and `ConstantKernel` (10**level), with default
  bounds and start values for the new roles `variance`, `offset`, `alpha` and `level` in both spaces.
- Log10 or linear storage per hyperparameter: `space="linear"` (or `space={"period": "linear"}`) on every GP+
  kernel, on `LogScaleKernel` (output scale) and on `LogGaussianLikelihood` (noise). The default stays log10, and
  log10 models start and train exactly as before. `kernel.natural(role)` gives a value in natural units.
- `gpplus.config.PARAMETER_DEFAULTS`: one table of bounds and start values for every hyperparameter role
  (lengthscale, period, outputscale, noise, power, variance, offset, alpha, level), for both spaces;
  kernel-specific rows such as `"PeriodicKernel.lengthscale"` win over the plain role.
  `register_parameter_default` adds a role for a new kernel.
- `gpplus.training.find_missing_defaults(model)`: hyperparameters with no start values (for GUIs to ask about);
  `DefaultParameterInitializer(strict=True)` raises on them, otherwise a warning is logged.
- Start-value methods `log_normal` / `log_uniform` (drawn in log10 units, stored as 10**v), and `"units": "log10"`
  in a user config so one config works for log10 and linear parameters.
- `gpplus.model_io`: `save_model` / `load_model`, `save_kernel` / `load_kernel`, `save_init_config` /
  `load_init_config` as plain JSON (structure, spaces, bounds, start-value setup, optional trained values).
  Custom kernels are stored by import path; a bare name saves to the user library (`~/.gpplus/library`).
- `GPTrainer(backend="loky" | "threading")`: joblib backend for the restarts (default None keeps loky on CPU,
  threading on GPUs); `n_jobs=1` runs them one after another in this process.

### Fixed
- Training with `torch.optim.LBFGS` recorded each restart's loss from before the optimizer step (what
  `LBFGS.step()` returns), so the best restart was picked by its starting loss. The loss of the final
  parameters is now recorded.
- `GPR` default-kernel warning said `ard_num_dims=None` (single lengthscale); the default uses one lengthscale per input.
