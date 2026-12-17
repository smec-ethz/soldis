from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Concatenate, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax._src.tree_util import register_pytree_node_class

from soldis.linear import CG, GMRES
from soldis.linear._core import (
    DirectLinearSolver,
    LinearSolver,
    LinearSolverResult,
    LinearSolverVariant,
)
from soldis.typing import Fn, Jacobian, JacobianFunc, JacobianT, Mv, Y


class SolverState(NamedTuple):
    value: Array
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    residual: Array
    iteration: Array  # int
    converged: Array  # bool


@dataclass(frozen=True)
class SolverOptions:
    maxiter: int = 50
    tol: float = 1e-10
    verbose: bool = False
    symmetric: bool = True  # Whether the jacobian should be assumed to be symmetric


def _default_jvp_factory[**P](
    func: Fn[Y, P],
) -> Callable[Concatenate[Y, P], Callable[[Y], Array]]:
    def jvp(primal: Y, *args: P.args, **kwargs: P.kwargs) -> Callable[[Y], Array]:
        """Returns a function that computes the Jacobian-vector product at `primal`."""

        def mv(v: Y) -> Array:
            _, jvp_out = jax.jvp(lambda x: func(x, *args, **kwargs), (primal,), (v,))
            return jvp_out

        return mv

    return jvp


def _tangent_linear_solve(
    matvec: Callable[[Y], Array],
    b: Array,
    symmetric: bool = True,
    solve: LinearSolver[Mv]
    | Callable[[Callable[[Y], Array], Array], Array]
    | None = None,
) -> Y:
    """Solve the tangent linear system for implicit differentiation of a root.

    Called by ``jax.lax.custom_root`` during differentiation.  When the forward
    pass finds ``x*`` such that ``f(x*, p) = 0``, the backward pass needs::

        dx*/dp = -(df/dx)^{-1}  df/dp

    ``custom_root`` supplies:

    - ``matvec = df/dx |_{x*}`` — the Jacobian as a callable (JVP), so
      ``matvec(v)`` computes ``J @ v``
    - ``b = -df/dp · dp`` — the RHS vector

    This function solves ``J @ dx = b`` for ``dx`` using CG if `symmetric` is true GMRES if not,
    or with the `solve` callable if the latter is provided.

    This function can optionally configured with

    - `symmetric`: whether the Jacobian can be assumed to be symmetric.

    - `solve`: a callable([matvec,b]) that solves the linear system ``matvec(v) = b`` for ``v``.
    Note: Direct solvers can be used with a wrapper that computes the Jacobian
    ``lin_solve = lambda mv, b: jnp.linalg.solve(jax.jacfwd(mv)(jnp.zeros_like(b)), b)``

    Returns:
        ``dx`` satisfying ``(df/dx)|_{x*} @ dx = y``, which gives the
        implicit gradient ``dx*/dp = -(df/dx)^{-1} df/dp``.

    """
    if solve is None:
        if symmetric:
            cg = CG()  # we could make the linear solver configurable here if desired

            def _solve(mv, b):
                return cg(mv, b)[0]  # ignore CG diagnostics; we only need the solution
        else:
            gmres = GMRES()

            def _solve(mv, b):
                return gmres(mv, b)[0]
    else:
        if isinstance(solve, LinearSolver):

            def _solve(mv, b):
                return solve(mv, b)[0]
        else:
            _solve = solve

    return jax.lax.custom_linear_solve(
        matvec, b, solve=_solve, transpose_solve=_solve, symmetric=symmetric
    )


class _Solver[SolverOptionsT: SolverOptions, JacobianT: Jacobian, **P](ABC):
    fn: Fn[Array, P]

    linear_solver: LinearSolver[JacobianT]
    """Callable that takes (A, b) and returns the solution x to Ax = b. Where A is either
    a matrix or a function representing a matrix-vector product, depending on the type of
    Linearization."""

    jac: JacobianFunc[Array, P, JacobianT]
    """Callable that takes (y, *args) and returns the Jacobian matrix or matrix-vector
    product function."""

    options: SolverOptionsT
    """Solver options. Subclasses may define custom options by extending SolverOptions."""

    tangent_linear_solver: (
        LinearSolver[Mv] | Callable[[Callable[[Y], Array], Array], Array] | None
    )
    """Solver used for the tangent linear system during implicit differentiation."""

    def __init_subclass__(cls) -> None:
        """Automatically register subclasses as pytree node classes."""
        register_pytree_node_class(cls)

    def tree_flatten(self):
        aux_data = (self.fn, self.linear_solver, self.jac, self.options)
        return (), aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        fn, linear_solver, jac, options = aux_data
        return cls(fn, linear_solver, jac, options=options)

    def __init__(
        self,
        fn: Fn[Array, P],
        lin_solver: LinearSolver[JacobianT] | None = None,
        jac: JacobianFunc[Array, P, JacobianT] | None = None,
        tangent_lin_solver: LinearSolver[Mv]
        | Callable[[Callable[[Y], Array], Array], Array]
        | None = None,
        *,
        options: SolverOptionsT | None = None,
        **kwargs,
    ) -> None:
        self.fn = fn

        if lin_solver is None:
            _lin_solver = DirectLinearSolver()
        else:
            _lin_solver = lin_solver
        self.linear_solver = _lin_solver  # ty: ignore[invalid-assignment]

        if tangent_lin_solver is None:
            if self.linear_solver.variant == LinearSolverVariant.MATRIX_FREE:
                self.tangent_linear_solver = self.linear_solver  # ty: ignore[invalid-assignment]
            else:
                self.tangent_linear_solver = (
                    None  # We trust the default from _tangent_linear_solve
                )
        else:
            self.tangent_linear_solver = tangent_lin_solver

        if jac is not None:
            self.jac = jac
        else:
            # for matrix-free, use jvp
            if _lin_solver.variant == LinearSolverVariant.MATRIX_FREE:
                jac_fn = _default_jvp_factory(fn)
            else:  # for direct, use jacfwd
                jac_fn = jax.jacfwd(fn)

            # construct linearization and done
            self.jac = jac_fn  # ty: ignore[invalid-assignment]

        # handle options
        if options is None:
            self.options = self._make_default_options(**kwargs)  # ty: ignore[invalid-assignment]
        elif kwargs:
            raise TypeError(
                "Pass either an options instance or option keyword arguments, not both"
            )
        else:
            self.options = options

    def _root(self, y0: Array, *args: P.args, **kwargs: P.kwargs) -> SolverState:
        """Raw Newton iteration without implicit differentiation."""
        state = self.init(y0, *args, **kwargs)

        def cond_fn(state: SolverState) -> Array:
            return jnp.logical_not(self.terminate(state))

        def body_fn(state: SolverState) -> SolverState:
            return self.step(state)

        final_state = jax.lax.while_loop(cond_fn, body_fn, state)
        return final_state

    def root(self, y0: Y, *args: P.args, **kwargs: P.kwargs) -> SolverState:
        """Find root with implicit differentiation via jax.lax.custom_root.

        The returned state.value carries implicit gradients (via custom_root).
        Other state fields (residual, iteration, converged) are non-differentiable
        diagnostics from the raw Newton iteration.

        Key design: ``_root`` (the Newton while_loop) lives **inside** the
        ``solve`` closure passed to ``custom_root``. ``custom_root`` is built on
        ``custom_jvp``, so when the function is differentiated (e.g. via
        ``jax.linearize``), JAX invokes the custom JVP *rule* rather than tracing
        through the rule's own primal call under the outer JVP. Concretely, the
        Newton iterations are called inside ``custom_jvp``'s rule execution where
        the outer JVP transformation has already been consumed — the while_loop
        and the CG solver inside it never see the outer JVP.
        """

        def f(x: Y) -> Array:
            return self.fn(x, *args, **kwargs)

        def solve(
            f: Callable[[Y], Array], x0: Y
        ) -> tuple[Array, tuple[Array, Array, Array]]:
            """Run Newton from x0 and return the converged value plus diagnostics.

            Called by custom_root during the (custom_jvp) forward pass.
            Because we are inside the custom_jvp rule at this point, the outer
            JVP transformation has already been consumed — _root's while_loop
            and CG solver are not traced under the outer JVP.

            The diagnostics are returned as ``aux`` so that they leave as real
            outputs of the ``custom_root`` primitive.  They are cast to float
            because ``custom_root``'s JVP rule builds their (zero) tangents with
            ``ad_util.zeros_like_jaxval``, which produces an int/bool tangent for
            an int/bool primal, where ``custom_jvp`` requires ``float0``.  The
            original dtypes are restored by the caller.
            """
            state = self._root(x0, *args, **kwargs)
            return state.value, (
                state.residual,
                state.iteration.astype(state.residual.dtype),
                state.converged.astype(state.residual.dtype),
            )

        def tangent_solve(g: Callable[[Y], Array], y: Array) -> Y:
            """Solve the tangent linear system for the backward pass.

            ``custom_root`` calls this during reverse-mode AD instead of
            differentiating through the Newton iterations.

            Args:
                g: The Jacobian of ``f`` at the root ``x*``, provided as a
                    callable (JVP): ``g(v)`` computes ``(df/dx)|_{x*} @ v``.
                y: The right-hand side, derived from upstream gradients via the
                    chain rule: ``y = -df/dp · dp``.

            Returns:
                ``dx`` satisfying ``(df/dx)|_{x*} @ dx = y``, which gives the
                implicit gradient ``dx*/dp = -(df/dx)^{-1} df/dp``.
            """
            return _tangent_linear_solve(
                g, y, symmetric=self.options.symmetric, solve=self.tangent_linear_solver
            )

        value, (residual, iteration, converged) = jax.lax.custom_root(
            f, y0, solve, tangent_solve, has_aux=True
        )

        return SolverState(
            value=value,
            args=args,
            kwargs=kwargs,
            residual=residual,
            iteration=iteration.astype(int),
            converged=converged.astype(bool),
        )

    def compute_increment(
        self, y: Y, args: tuple[Any, ...], kwargs: dict[str, Any], b: Array
    ) -> LinearSolverResult:
        A = self.jac(y, *args, **kwargs)
        return self.linear_solver(A, b)

    @abstractmethod
    def init(self, y0: Y, *args: P.args, **kwargs: P.kwargs) -> SolverState: ...

    @abstractmethod
    def step(self, state: SolverState) -> SolverState: ...

    @abstractmethod
    def terminate(self, state: SolverState) -> Array: ...

    def _make_default_options(self, **kwargs) -> SolverOptions:
        """Construct default options. Override in subclasses for custom options."""
        return SolverOptions(**kwargs)
