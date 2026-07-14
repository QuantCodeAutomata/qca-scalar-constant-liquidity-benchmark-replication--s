"""
Utility functions for symmetric positive-definite (SPD) matrices.

All routines operate on 2-D NumPy arrays and assume real, symmetric inputs
unless stated otherwise.  Eigendecomposition-based helpers always symmetrize
the result to suppress floating-point asymmetry.
"""

import numpy as np
from numpy.typing import NDArray
from scipy import linalg


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def symmetrize(A: FloatArray) -> FloatArray:
    """Return the symmetric part of *A*.

    Parameters
    ----------
    A:
        Square real matrix of shape ``(n, n)``.

    Returns
    -------
    FloatArray
        ``(A + A.T) / 2``, which is the nearest symmetric matrix to *A*
        in the Frobenius norm.

    Examples
    --------
    >>> import numpy as np
    >>> from src.matrix_utils import symmetrize
    >>> A = np.array([[1.0, 2.0], [3.0, 4.0]])
    >>> symmetrize(A)
    array([[1. , 2.5],
           [2.5, 4. ]])
    """
    return (A + A.T) / 2.0


def is_spd(A: FloatArray, tol: float = 1e-10) -> bool:
    """Check whether *A* is symmetric positive-definite.

    Parameters
    ----------
    A:
        Square real matrix of shape ``(n, n)``.
    tol:
        Minimum eigenvalue threshold.  All eigenvalues must exceed *tol*
        for the matrix to be considered SPD.

    Returns
    -------
    bool
        ``True`` if every eigenvalue of ``symmetrize(A)`` is strictly
        greater than *tol*, ``False`` otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> from src.matrix_utils import is_spd
    >>> is_spd(np.eye(3))
    True
    >>> is_spd(np.zeros((3, 3)))
    False
    """
    eigvals = np.linalg.eigvalsh(symmetrize(A))
    return bool(np.all(eigvals > tol))


def spd_sqrt(A: FloatArray) -> FloatArray:
    """Compute the symmetric SPD square root of *A*.

    Returns the unique symmetric positive-definite matrix *B* such that
    ``B @ B == A`` (up to floating-point precision).

    Parameters
    ----------
    A:
        SPD matrix of shape ``(n, n)``.

    Returns
    -------
    FloatArray
        Symmetric square root ``A^{1/2}`` of shape ``(n, n)``.

    Raises
    ------
    ValueError
        If *A* is not positive-definite (minimum eigenvalue ≤ 0).

    Notes
    -----
    Uses the eigendecomposition ``A = Q Λ Qᵀ`` and returns
    ``B = Q Λ^{1/2} Qᵀ``.

    Examples
    --------
    >>> import numpy as np
    >>> from src.matrix_utils import spd_sqrt
    >>> A = np.array([[4.0, 0.0], [0.0, 9.0]])
    >>> spd_sqrt(A)
    array([[2., 0.],
           [0., 3.]])
    """
    A = symmetrize(A)
    eigvals, eigvecs = np.linalg.eigh(A)
    if np.any(eigvals <= 0.0):
        raise ValueError(
            f"Matrix is not positive-definite; minimum eigenvalue = {eigvals.min():.3e}"
        )
    B = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    return symmetrize(B)


def spd_inv_sqrt(A: FloatArray) -> FloatArray:
    """Compute the symmetric SPD inverse square root of *A*.

    Returns the unique symmetric positive-definite matrix *B* such that
    ``B @ B == inv(A)`` (equivalently, ``B @ A @ B == I``).

    Parameters
    ----------
    A:
        SPD matrix of shape ``(n, n)``.

    Returns
    -------
    FloatArray
        Symmetric inverse square root ``A^{-1/2}`` of shape ``(n, n)``.

    Raises
    ------
    ValueError
        If *A* is not positive-definite (minimum eigenvalue ≤ 0).

    Notes
    -----
    Uses the eigendecomposition ``A = Q Λ Qᵀ`` and returns
    ``B = Q Λ^{-1/2} Qᵀ``.

    Examples
    --------
    >>> import numpy as np
    >>> from src.matrix_utils import spd_inv_sqrt
    >>> A = np.array([[4.0, 0.0], [0.0, 9.0]])
    >>> spd_inv_sqrt(A)
    array([[0.5       , 0.        ],
           [0.        , 0.33333333]])
    """
    A = symmetrize(A)
    eigvals, eigvecs = np.linalg.eigh(A)
    if np.any(eigvals <= 0.0):
        raise ValueError(
            f"Matrix is not positive-definite; minimum eigenvalue = {eigvals.min():.3e}"
        )
    B = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return symmetrize(B)


def spd_inv(A: FloatArray) -> FloatArray:
    """Compute the inverse of an SPD matrix via eigendecomposition.

    Parameters
    ----------
    A:
        SPD matrix of shape ``(n, n)``.

    Returns
    -------
    FloatArray
        ``A^{-1}`` of shape ``(n, n)``, guaranteed symmetric.

    Raises
    ------
    ValueError
        If *A* is not positive-definite (minimum eigenvalue ≤ 0).

    Notes
    -----
    Uses the eigendecomposition ``A = Q Λ Qᵀ`` and returns
    ``A^{-1} = Q Λ^{-1} Qᵀ``.  For solving linear systems prefer
    :func:`solve_spd`, which is numerically cheaper.

    Examples
    --------
    >>> import numpy as np
    >>> from src.matrix_utils import spd_inv
    >>> A = np.array([[2.0, 0.0], [0.0, 4.0]])
    >>> spd_inv(A)
    array([[0.5  , 0.   ],
           [0.   , 0.25 ]])
    """
    A = symmetrize(A)
    eigvals, eigvecs = np.linalg.eigh(A)
    if np.any(eigvals <= 0.0):
        raise ValueError(
            f"Matrix is not positive-definite; minimum eigenvalue = {eigvals.min():.3e}"
        )
    A_inv = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
    return symmetrize(A_inv)


def solve_spd(A: FloatArray, b: FloatArray) -> FloatArray:
    """Solve the linear system ``A x = b`` for an SPD coefficient matrix.

    Parameters
    ----------
    A:
        SPD matrix of shape ``(n, n)``.
    b:
        Right-hand side array of shape ``(n,)`` or ``(n, k)``.

    Returns
    -------
    FloatArray
        Solution array *x* with the same shape as *b*.

    Notes
    -----
    Delegates to :func:`scipy.linalg.solve` with ``assume_a='pos'``, which
    uses a Cholesky factorisation and is therefore roughly twice as fast as
    the general LU solver for large matrices.

    Examples
    --------
    >>> import numpy as np
    >>> from src.matrix_utils import solve_spd
    >>> A = np.array([[4.0, 0.0], [0.0, 9.0]])
    >>> b = np.array([8.0, 27.0])
    >>> solve_spd(A, b)
    array([2., 3.])
    """
    return linalg.solve(A, b, assume_a="pos")
