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

### Fixed
- Training with `torch.optim.LBFGS` recorded each restart's loss from before the optimizer step (what
  `LBFGS.step()` returns), so the best restart was picked by its starting loss. The loss of the final
  parameters is now recorded.
- `GPR` default-kernel warning said `ard_num_dims=None` (single lengthscale); the default uses one lengthscale per input.
- `gpplus.kernels.AdditiveGaussianKernel`: average of one-input Gaussian kernels, one log10 roughness per input.
  Meant to be added to the full Gaussian kernel: `LogScale(Gaussian) + LogScale(AdditiveGaussian)`.
