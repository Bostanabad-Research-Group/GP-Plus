# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Warning when `torch.optim.LBFGS` is used without `line_search_fn` (fixed unit steps, 20 iterations by default).

### Fixed
- Training with `torch.optim.LBFGS` recorded each restart's loss from before the optimizer step (what
  `LBFGS.step()` returns), so the best restart was picked by its starting loss. The loss of the final
  parameters is now recorded.
