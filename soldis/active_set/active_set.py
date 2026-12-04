"""Active-set outer solver wrapping an inner nonlinear solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Concatenate, Generic, NamedTuple, ParamSpec, Protocol, TypeVar

import jax
import jax.numpy as jnp
from jax import Array
from jax._src.tree_util import register_pytree_node_class

P = ParamSpec("P")
Y = TypeVar("Y", bound=Array)
Y_co = TypeVar("Y_co", bound=Array, covariant=True)


class _InnerResult(Protocol[Y_co]):
    @property
    def value(self) -> Y_co: ...


class InnerSolver(Protocol[Y]):
    """Minimal interface required of an inner nonlinear solver.

    Both ``fn`` and ``root`` must accept ``(y, active_set, *args, **kwargs)``.
    """

    fn: Callable[..., Array]

    def root(self, y0: Y, active_set: Array, *args: Any, **kwargs: Any) -> _InnerResult[Y]: ...


class ActiveSetState(NamedTuple, Generic[Y]):
    """Outer active-set iteration state and diagnostics."""

    value: Y
    active_set: Array  # bool
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    residual: Array
    iteration: Array  # int
    added: Array  # int
    removed: Array  # int
    converged: Array  # bool


@dataclass(frozen=True)
class ActiveSetOptions:
    maxiter: int = 20
    tol: float = 1e-6
    verbose: bool = False


@register_pytree_node_class
class ActiveSetSolver(Generic[Y, P]):
    """Alternate inner nonlinear solves with active-set mask updates.

    Expects ``inner.fn``, ``inner.root``, and ``update_fn`` to take
    ``(y, active_set, *args, **kwargs)``.
    """

    inner: InnerSolver[Y]
    update_fn: Callable[Concatenate[Y, Array, P], Array]
    options: ActiveSetOptions
    norm_fn: Callable[[Array], Array]

    def __init__(
        self,
        inner: InnerSolver[Y],
        update_fn: Callable[Concatenate[Y, Array, P], Array],
        *,
        options: ActiveSetOptions | None = None,
        norm_fn: Callable[[Array], Array] = jnp.linalg.norm,
        **kwargs: Any,
    ) -> None:
        self.inner = inner
        self.update_fn = update_fn
        self.norm_fn = norm_fn
        if options is None:
            self.options = ActiveSetOptions(**kwargs)
        elif kwargs:
            raise TypeError(
                "Pass either an options instance or option keyword arguments, not both"
            )
        else:
            self.options = options

    def tree_flatten(self):
        return (), (self.inner, self.update_fn, self.options, self.norm_fn)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        inner, update_fn, options, norm_fn = aux_data
        return cls(inner, update_fn, options=options, norm_fn=norm_fn)

    def init(
        self,
        y0: Y,
        active_set0: Array,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> ActiveSetState[Y]:
        active_set = jnp.asarray(active_set0, dtype=bool)
        initial_residual = self.inner.fn(y0, active_set, *args, **kwargs)
        zero = jnp.asarray(0)
        return ActiveSetState(
            value=y0,
            active_set=active_set,
            args=args,
            kwargs=kwargs,
            residual=initial_residual,
            iteration=zero,
            added=zero,
            removed=zero,
            converged=jnp.asarray(False),
        )

    def step(self, state: ActiveSetState[Y]) -> ActiveSetState[Y]:
        previous_set = state.active_set
        inner_state = self.inner.root(
            state.value, previous_set, *state.args, **state.kwargs
        )
        new_value = inner_state.value
        new_set = jnp.asarray(
            self.update_fn(new_value, previous_set, *state.args, **state.kwargs),
            dtype=bool,
        )
        new_residual = self.inner.fn(new_value, new_set, *state.args, **state.kwargs)

        added = jnp.sum(new_set & ~previous_set)
        removed = jnp.sum(previous_set & ~new_set)
        unchanged = jnp.array_equal(new_set, previous_set)
        residual_norm = self.norm_fn(new_residual)
        new_converged = (
            unchanged
            & (residual_norm < self.options.tol)
            & jnp.isfinite(residual_norm)
            & jnp.all(jnp.isfinite(new_value))
        )
        return state._replace(
            value=new_value,
            active_set=new_set,
            residual=new_residual,
            iteration=state.iteration + 1,
            added=added,
            removed=removed,
            converged=new_converged,
        )

    def terminate(self, state: ActiveSetState[Y]) -> Array:
        residual_norm = self.norm_fn(state.residual)
        if self.options.verbose:
            jax.debug.print(
                "Active set {}/{}; active={}; +{}/-{}; residual={}",
                state.iteration,
                self.options.maxiter,
                jnp.sum(state.active_set),
                state.added,
                state.removed,
                residual_norm,
            )
        non_finite = (state.iteration > 0) & (
            ~jnp.isfinite(residual_norm) | ~jnp.all(jnp.isfinite(state.value))
        )
        return state.converged | (state.iteration >= self.options.maxiter) | non_finite

    def solve(
        self,
        y0: Y,
        active_set0: Array,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> ActiveSetState[Y]:
        """Run active-set iteration inside jax.lax.while_loop."""
        state = self.init(y0, active_set0, *args, **kwargs)

        def cond_fn(state: ActiveSetState[Y]) -> Array:
            return jnp.logical_not(self.terminate(state))

        def body_fn(state: ActiveSetState[Y]) -> ActiveSetState[Y]:
            return self.step(state)

        return jax.lax.while_loop(cond_fn, body_fn, state)
