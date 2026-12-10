from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Concatenate, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import Array
from jax._src.tree_util import register_pytree_node_class

__all__ = [
    "ActiveSetOptions",
    "ActiveSetSolver",
    "ActiveSetState",
    "InnerSolver",
]


class _InnerResult[Y: Array](Protocol):
    @property
    def value(self) -> Y: ...

    @property
    def residual(self) -> Array: ...


class InnerSolver[Y: Array](Protocol):
    fn: Callable[..., Array]

    def root(
        self, y0: Y, active_set: Array, *args: Any, **kwargs: Any
    ) -> _InnerResult[Y]: ...


class ActiveSetState[Y: Array](NamedTuple):
    value: Y
    active_set: Array  # bool
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    residual_norm: Array
    iteration: Array  # int
    added: Array | None  # int
    removed: Array | None  # int
    converged: Array  # bool


@dataclass(frozen=True)
class ActiveSetOptions:
    maxiter: int = 20
    tol: float = 1e-6
    verbose: bool = False


@register_pytree_node_class
class ActiveSetSolver[Y: Array, **P]:
    """Outer active-set solver wrapping an inner nonlinear solver.

    Use ``solve`` to find ``(y, A)`` satisfying ``f(y, A) = 0`` for a boolean
    active-set mask ``A``.

    Each ``step``:
        1. Solves ``f(y, A) = 0`` for the current mask with ``inner.root``.
        2. Updates ``A`` with ``update_fn``.
        3. Sets ``converged`` if ``A`` is unchanged, the residual norm is
           below ``tol``, and ``y`` is finite.

    ``terminate`` stops on ``converged``, ``maxiter``, or non-finite values.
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
        count = zero if self.options.verbose else None
        return ActiveSetState(
            value=y0,
            active_set=active_set,
            args=args,
            kwargs=kwargs,
            residual_norm=self.norm_fn(initial_residual),
            iteration=zero,
            added=count,
            removed=count,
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

        verbose = self.options.verbose
        added = jnp.sum(new_set & ~previous_set) if verbose else None
        removed = jnp.sum(previous_set & ~new_set) if verbose else None

        residual_norm = self.norm_fn(inner_state.residual)
        new_converged = (
            jnp.array_equal(new_set, previous_set)
            & (residual_norm < self.options.tol)
            & jnp.all(jnp.isfinite(new_value))
        )
        return state._replace(
            value=new_value,
            active_set=new_set,
            residual_norm=residual_norm,
            iteration=state.iteration + 1,
            added=added,
            removed=removed,
            converged=new_converged,
        )

    def terminate(self, state: ActiveSetState[Y]) -> Array:
        if self.options.verbose:
            jax.debug.print(
                "Active set {}/{}; active={}; +{}/-{}; residual={}",
                state.iteration,
                self.options.maxiter,
                jnp.sum(state.active_set),
                state.added,
                state.removed,
                state.residual_norm,
            )
        non_finite = (state.iteration > 0) & (
            ~jnp.isfinite(state.residual_norm) | ~jnp.all(jnp.isfinite(state.value))
        )
        return state.converged | (state.iteration >= self.options.maxiter) | non_finite

    def solve(
        self,
        y0: Y,
        active_set0: Array,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> ActiveSetState[Y]:
        state = self.init(y0, active_set0, *args, **kwargs)

        def cond_fn(state: ActiveSetState[Y]) -> Array:
            return jnp.logical_not(self.terminate(state))

        def body_fn(state: ActiveSetState[Y]) -> ActiveSetState[Y]:
            return self.step(state)

        return jax.lax.while_loop(cond_fn, body_fn, state)
