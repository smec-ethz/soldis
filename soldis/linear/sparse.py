from __future__ import annotations

from jax import Array
from jax.experimental.sparse.linalg import spsolve

from soldis.linear._core import (
    LinearSolver,
    LinearSolverResult,
    LinearSolverVariant,
    Preconditioner,
)

_TATVA_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    from tatva.sparse import ColoredMatrix  # ty: ignore[import-not-found]
except ModuleNotFoundError as exc:
    _TATVA_IMPORT_ERROR = exc


class SparseTatva(LinearSolver["ColoredMatrix"]):
    variant = LinearSolverVariant.DIRECT

    def __init__(self) -> None:
        if _TATVA_IMPORT_ERROR is not None:
            raise ModuleNotFoundError(
                "SparseTatva requires the optional dependency 'tatva'. "
                "Install it to use soldis.linear.SparseTatva."
            ) from _TATVA_IMPORT_ERROR

    def __call__(
        self, A: ColoredMatrix, b: Array, M: Preconditioner = None
    ) -> LinearSolverResult:
        return spsolve(A.data, A.indices, A.indptr, b), None
