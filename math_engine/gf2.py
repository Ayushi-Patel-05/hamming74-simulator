"""Linear algebra over GF(2) = {0, 1}, written from scratch.

Bits are vectors in the vector space GF(2)^n.  Addition is XOR (mod 2) and the
only scalars are 0 and 1.  Nothing here calls numpy.linalg: only elementwise
numpy operations are used.
"""
import itertools
import numpy as np


def as_gf2(a):
    """Return a copy of `a` as a uint8 array reduced mod 2."""
    return (np.asarray(a, dtype=np.int64) % 2).astype(np.uint8)


def add(a, b):
    """Vector / matrix addition in GF(2): (a + b) mod 2 == XOR."""
    return as_gf2(np.asarray(a, dtype=np.int64) + np.asarray(b, dtype=np.int64))


def scalar_mul(c, a):
    """Scalar multiplication; c must be 0 or 1."""
    if c not in (0, 1):
        raise ValueError("the only scalars in GF(2) are 0 and 1")
    return as_gf2(c * np.asarray(a, dtype=np.int64))


def matmul(A, B):
    """Matrix product over GF(2) (ordinary product, then reduce mod 2).

    Works for 1-D vectors too: a 1-D left operand is a row vector, a 1-D right
    operand is a column vector.
    """
    return as_gf2(np.asarray(A, dtype=np.int64) @ np.asarray(B, dtype=np.int64))


def transpose(A):
    return np.asarray(A).T.copy()


def rref(A):
    """Reduced row echelon form over GF(2) (Gauss-Jordan elimination).

    Returns (R, pivot_columns).  Row swaps and row additions (XOR) only,
    because every non-zero element of GF(2) is its own inverse.
    """
    R = as_gf2(A).copy()
    if R.ndim != 2:
        raise ValueError("rref expects a 2-D matrix")
    rows, cols = R.shape
    pivots = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        # find a row at or below r with a 1 in column c
        pivot_row = None
        for i in range(r, rows):
            if R[i, c] == 1:
                pivot_row = i
                break
        if pivot_row is None:
            continue
        if pivot_row != r:
            R[[r, pivot_row]] = R[[pivot_row, r]]
        for i in range(rows):
            if i != r and R[i, c] == 1:
                R[i] ^= R[r]
        pivots.append(c)
        r += 1
    return R, pivots


def rank(A):
    """Rank of A over GF(2) = number of pivots in the RREF."""
    return len(rref(A)[1])


def nullspace(A):
    """Basis of the null space {x : A x = 0} over GF(2).

    Returns an array whose rows are basis vectors (shape (n - rank, n)).
    Built from the RREF: one basis vector per free column.
    """
    R, pivots = rref(A)
    n = R.shape[1]
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for f in free:
        x = np.zeros(n, dtype=np.uint8)
        x[f] = 1
        for row_idx, p in enumerate(pivots):
            x[p] = R[row_idx, f]   # x_p = -R[row, f] = R[row, f] in GF(2)
        basis.append(x)
    if not basis:
        return np.zeros((0, n), dtype=np.uint8)
    return np.array(basis, dtype=np.uint8)


def span(basis):
    """All 2^k linear combinations of the rows of `basis` (as a set of tuples)."""
    basis = as_gf2(basis)
    k, n = basis.shape
    out = set()
    for coeffs in itertools.product((0, 1), repeat=k):
        v = np.zeros(n, dtype=np.uint8)
        for c, b in zip(coeffs, basis):
            if c:
                v ^= b
        out.add(tuple(int(x) for x in v))
    return out
