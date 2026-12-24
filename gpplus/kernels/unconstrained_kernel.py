"""Base class for GP+ kernels.

:class:`UnconstrainedKernel` stores every hyperparameter as a raw value passed through a constraint (by default a
:class:`~gpplus.constraints.SoftClamp`, an identity inside its bounds with soft tails). The constrained value is
in log10 units by default, so a kernel uses ``10**value``; ``space="linear"`` (or a dict per hyperparameter, e.g.
``{"period": "linear"}``) stores the plain value instead. Subclasses read hyperparameters with
:meth:`~UnconstrainedKernel.natural` (natural units) or :meth:`~UnconstrainedKernel.natural_root`, and register
extra ones with ``_register_hyperparameter``, which takes its default bounds from
:data:`gpplus.config.PARAMETER_DEFAULTS`. :meth:`~UnconstrainedKernel.covar_dist` computes (squared) distances.
"""

import warnings
from typing import Optional, Tuple

import torch
from gpytorch.kernels import Kernel
from gpytorch.priors import Prior
from torch import Tensor

from ..config.parameter_defaults import default_constraint, natural_root, resolve_spaces, to_natural
from ..constraints import SoftClamp


class UnconstrainedKernel(Kernel):
    """Base class of GP+ kernels.

    Hyperparameters are stored in log10 space by default (the model uses ``10**v``). Pass
    ``space="linear"`` to store the quantity itself instead (GPyTorch style), or a dict such as
    ``space={"lengthscale": "log10", "period": "linear"}`` to choose per hyperparameter. The space sets
    the default constraint and start values (see :mod:`gpplus.config.parameter_defaults`); the kernel's
    formula does not change. Use :meth:`natural` to get a hyperparameter in natural units in either space.
    """

    has_lengthscale = False
    #: extra hyperparameter roles of the subclass (besides ``lengthscale``), e.g. ``("period",)``
    extra_hyperparameters: Tuple[str, ...] = ()

    def __init__(
        self,
        ard_num_dims: Optional[int] = None,
        batch_shape: Optional[torch.Size] = None,
        active_dims: Optional[Tuple[int, ...]] = None,
        lengthscale_prior: Optional[Prior] = None,
        lengthscale_constraint: Optional[SoftClamp] = None,
        eps: float = 1e-6,
        space=None,
        **kwargs,
    ):
        super(Kernel, self).__init__()  # Call Module's __init__ and Skip Kernel's __init__
        self._batch_shape = torch.Size([]) if batch_shape is None else batch_shape
        if active_dims is not None and not torch.is_tensor(active_dims):
            active_dims = torch.tensor(active_dims, dtype=torch.long)
        self.register_buffer("active_dims", active_dims)
        self.ard_num_dims = ard_num_dims

        self.eps = eps

        param_transform = kwargs.get("param_transform")

        roles = (("lengthscale",) if self.has_lengthscale else ()) + tuple(self.extra_hyperparameters)
        self._param_spaces = resolve_spaces(space, roles)
        # constructor arguments, used by gpplus.utils.model_saving to save and rebuild the kernel
        self._spec_args = {
            "ard_num_dims": ard_num_dims,
            "active_dims": None if active_dims is None else [int(i) for i in active_dims.tolist()],
        }
        if any(v != "log10" for v in self._param_spaces.values()):
            self._spec_args["space"] = dict(self._param_spaces)

        if lengthscale_constraint is None and self.has_lengthscale:
            lengthscale_constraint = default_constraint("lengthscale", self._param_spaces["lengthscale"], owner=self)

        if param_transform is not None:
            # warnings.warn(
            #     "The 'param_transform' argument is now deprecated. If you want to use a different "
            #     "transformation, specify a different 'lengthscale_constraint' instead.",
            #     DeprecationWarning,
            # )
            warnings.warn(
                "The 'param_transform' argument is now deprecated.",
                DeprecationWarning,
            )

        if self.has_lengthscale:
            lengthscale_num_dims = 1 if ard_num_dims is None else ard_num_dims
            self.register_parameter(
                name="raw_lengthscale",
                parameter=torch.nn.Parameter(
                    self._neutral_raw(
                        "lengthscale", lengthscale_constraint, (*self.batch_shape, 1, lengthscale_num_dims)
                    )
                ),
            )
            if lengthscale_prior is not None:
                if not isinstance(lengthscale_prior, Prior):
                    raise TypeError("Expected gpytorch.priors.Prior but got " + type(lengthscale_prior).__name__)
                self.register_prior(
                    "lengthscale_prior", lengthscale_prior, self._lengthscale_param, self._lengthscale_closure
                )
                # self.register_prior("lengthscale_prior", lengthscale_prior, "lengthscale")

            self.register_constraint("raw_lengthscale", lengthscale_constraint)

        self.distance_module = None
        # TODO: Remove this on next official PyTorch release.
        self.__pdist_supports_batch = True

    # ------------------------------------------------------------------
    # hyperparameter spaces
    # ------------------------------------------------------------------
    def param_space(self, role: str) -> str:
        """``"log10"`` or ``"linear"``: how hyperparameter ``role`` is stored."""
        return self._param_spaces.get(role, "log10")

    @property
    def param_spaces(self):
        return dict(self._param_spaces)

    def _neutral_raw(self, role, constraint, shape):
        """Raw tensor whose natural value is 1 (log10: 0, linear: 1)."""
        value = torch.zeros(shape) if self.param_space(role) == "log10" else torch.ones(shape)
        return constraint.inverse_transform(value) if constraint is not None else value

    def hyperparameter(self, role: str) -> Tensor:
        """Constrained value of ``role`` in its own space (log10 value or natural value)."""
        return getattr(self, f"raw_{role}_constraint").transform(getattr(self, f"raw_{role}"))

    def natural(self, role: str) -> Tensor:
        """Hyperparameter ``role`` in natural units (``10**v`` in log10 space, ``v`` in linear space)."""
        return to_natural(self.hyperparameter(role), self.param_space(role))

    def natural_root(self, role: str, p: float) -> Tensor:
        """``natural(role) ** (1/p)`` (stable in log10 space)."""
        return natural_root(self.hyperparameter(role), self.param_space(role), p)

    def _register_hyperparameter(self, role: str, num_dims: int, constraint=None, prior=None):
        """Register ``raw_<role>`` (shape ``batch x 1 x num_dims``) with its default constraint and prior."""
        if constraint is None:
            constraint = default_constraint(role, self.param_space(role), owner=self)
        self.register_parameter(
            name=f"raw_{role}",
            parameter=torch.nn.Parameter(self._neutral_raw(role, constraint, (*self.batch_shape, 1, num_dims))),
        )
        self.register_constraint(f"raw_{role}", constraint)
        if prior is not None:
            if not isinstance(prior, Prior):
                raise TypeError("Expected gpytorch.priors.Prior but got " + type(prior).__name__)
            self.register_prior(
                f"{role}_prior",
                prior,
                lambda m, r=role: m.hyperparameter(r),
                lambda m, v, r=role: m.initialize(
                    **{f"raw_{r}": getattr(m, f"raw_{r}_constraint").inverse_transform(torch.as_tensor(v))}
                ),
            )

    def covar_dist(
        self,
        x1: Tensor,
        x2: Tensor,
        diag: bool = False,
        last_dim_is_batch: bool = False,
        # square_dist: bool = False,
        ord: float = 2,
        **params,
    ) -> Tensor:
        r"""
        This is a helper method for computing the Euclidean distance between
        all pairs of points in :math:`\mathbf x_1` and :math:`\mathbf x_2`.

        :param x1: First set of data (... x N x D).
        :param x2: Second set of data (... x M x D).
        :param diag: Should the Kernel compute the whole kernel, or just the diag?
            If True, it must be the case that `x1 == x2`. (Default: False.)
        :param last_dim_is_batch: If True, treat the last dimension
            of `x1` and `x2` as another batch dimension.
            (Useful for additive structure over the dimensions). (Default: False.)
        :param square_dist:
            If True, returns the squared distance rather than the standard distance. (Default: False.)
        :return: The kernel matrix or vector. The shape depends on the kernel's evaluation mode:

            * `full_covar`: `... x N x M`
            * `full_covar` with `last_dim_is_batch=True`: `... x K x N x M`
            * `diag`: `... x N`
            * `diag` with `last_dim_is_batch=True`: `... x K x N`
        """
        if last_dim_is_batch:
            x1 = x1.transpose(-1, -2).unsqueeze(-1)
            x2 = x2.transpose(-1, -2).unsqueeze(-1)

        x1_eq_x2 = torch.equal(x1, x2)
        res = None

        if diag:
            # Special case the diagonal because we can return all zeros most of the time.
            if x1_eq_x2:
                return torch.zeros(*x1.shape[:-2], x1.shape[-2], dtype=x1.dtype, device=x1.device)
            else:
                res = torch.linalg.norm(x1 - x2, dim=-1, ord=ord)
                return res.pow(ord)
        else:
            res = torch.cdist(x1, x2, p=ord).clamp_min(1e-15)
            return res.pow(ord)
