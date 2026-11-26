"""Tests for math_engine/gf2.py: normal case, edge case, library/brute-force comparison."""
import itertools
import numpy as np
import pytest
from math_engine import gf2


def brute_nullspace(A):
    A = np.asarray(A)
    n = A.shape[1]
    return {v for v in itertools.product((0, 1), repeat=n)
            if not ((A.astype(int) @ np.array(v)) % 2).any()}


# ----------------------------------------------------------------- add
def test_add_normal():
    assert gf2.add([1, 0, 1, 1], [1, 1, 0, 1]).tolist() == [0, 1, 1, 0]

def test_add_edge_self_is_zero():
    v = np.array([1, 1, 0, 1, 0, 1, 1])
    assert not gf2.add(v, v).any()          # every vector is its own additive inverse

def test_add_vs_numpy_xor():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 2, (2, 50))
    assert (gf2.add(a, b) == np.bitwise_xor(a, b)).all()


# ------------------------------------------------------------- scalar_mul
def test_scalar_normal():
    assert gf2.scalar_mul(1, [1, 0, 1]).tolist() == [1, 0, 1]

def test_scalar_edge_zero():
    assert not gf2.scalar_mul(0, [1, 1, 1]).any()

def test_scalar_rejects_two():
    with pytest.raises(ValueError):
        gf2.scalar_mul(2, [1, 0])


# ----------------------------------------------------------------- matmul
def test_matmul_normal():
    A = [[1, 1], [0, 1]]
    assert gf2.matmul(A, A).tolist() == [[1, 0], [0, 1]]       # (I + N)^2 = I over GF(2)

def test_matmul_edge_vector():
    assert gf2.matmul([1, 1, 0], [[1], [1], [1]]).tolist() == [0]

def test_matmul_vs_numpy():
    rng = np.random.default_rng(2)
    A = rng.integers(0, 2, (5, 6)); B = rng.integers(0, 2, (6, 4))
    assert (gf2.matmul(A, B) == (A @ B) % 2).all()


# ------------------------------------------------------------------- rank
def test_rank_normal_identity():
    assert gf2.rank(np.eye(5, dtype=int)) == 5

def test_rank_edge_zero_matrix_and_dependent_rows():
    assert gf2.rank(np.zeros((3, 4), dtype=int)) == 0
    assert gf2.rank([[1, 1, 0], [0, 1, 1], [1, 0, 1]]) == 2   # row3 = row1 + row2

def test_rank_vs_bruteforce_nullity():
    rng = np.random.default_rng(3)
    for _ in range(25):
        A = rng.integers(0, 2, (rng.integers(1, 5), rng.integers(1, 7)))
        n = A.shape[1]
        # rank-nullity: |null space| = 2^(n - rank)
        assert len(brute_nullspace(A)) == 2 ** (n - gf2.rank(A))


# ------------------------------------------------------------------- rref
def test_rref_normal():
    R, piv = gf2.rref([[1, 1, 0], [0, 1, 1]])
    assert R.tolist() == [[1, 0, 1], [0, 1, 1]] and piv == [0, 1]

def test_rref_edge_needs_row_swap():
    R, piv = gf2.rref([[0, 1], [1, 0]])
    assert R.tolist() == [[1, 0], [0, 1]]

def test_rref_does_not_modify_input():
    A = np.array([[1, 1], [1, 0]], dtype=np.uint8)
    before = A.copy()
    gf2.rref(A)
    assert (A == before).all()


# -------------------------------------------------------------- nullspace
def test_nullspace_normal():
    ns = gf2.nullspace([[1, 1, 0], [0, 1, 1]])
    assert ns.tolist() == [[1, 1, 1]]

def test_nullspace_edge_trivial_and_full():
    assert gf2.nullspace(np.eye(3, dtype=int)).shape == (0, 3)
    assert gf2.nullspace(np.zeros((1, 3), dtype=int)).shape == (3, 3)

def test_nullspace_vs_bruteforce():
    rng = np.random.default_rng(4)
    for _ in range(25):
        A = rng.integers(0, 2, (rng.integers(1, 5), rng.integers(2, 8)))
        ns = gf2.nullspace(A)
        assert gf2.span(ns) == brute_nullspace(A) if len(ns) else brute_nullspace(A) == {tuple([0] * A.shape[1])}
