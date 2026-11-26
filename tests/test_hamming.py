"""Tests for math_engine/hamming.py."""
import itertools
import numpy as np
import pytest
from math_engine import hamming as hm, gf2
from ds.bitops import pack_bits

MESSAGES = [np.array(m, dtype=np.uint8) for m in itertools.product((0, 1), repeat=4)]


# ------------------------------------------------------------- G and H
def test_G_H_shapes_and_orthogonality():
    assert hm.G.shape == (4, 7) and hm.H.shape == (3, 7)
    assert not gf2.matmul(hm.G, gf2.transpose(hm.H)).any()      # G H^T = 0

def test_H_columns_distinct_nonzero():
    cols = {tuple(hm.H[:, j]) for j in range(7)}
    assert len(cols) == 7 and (0, 0, 0) not in cols

def test_ranks_vs_numpy():
    assert gf2.rank(hm.G) == 4 and gf2.rank(hm.H) == 3
    assert np.linalg.matrix_rank(hm.G) == 4                      # library cross-check


# --------------------------------------------------------------- encode
def test_encode_known_codeword():
    assert hm.encode_block([1, 0, 1, 1]).tolist() == [1, 0, 1, 1, 0, 1, 0]

def test_encode_edge_zero_and_systematic():
    assert not hm.encode_block([0, 0, 0, 0]).any()
    for m in MESSAGES:
        assert (hm.encode_block(m)[:4] == m).all()               # first 4 bits are the message

def test_encode_vs_numpy():
    for m in MESSAGES:
        assert (hm.encode_block(m) == (m.astype(int) @ hm.G.astype(int)) % 2).all()

def test_encode_rejects_wrong_length():
    with pytest.raises(ValueError):
        hm.encode_block([1, 0, 1])


# ------------------------------------------------------------- syndrome
def test_syndrome_zero_for_codewords():
    for m in MESSAGES:
        assert not hm.syndrome(hm.encode_block(m)).any()

def test_syndrome_equals_column_of_H_for_single_error():
    cw = hm.encode_block([1, 1, 0, 1])
    for i in range(7):
        r = cw.copy(); r[i] ^= 1
        assert (hm.syndrome(r) == hm.H[:, i]).all()

def test_syndrome_vs_numpy():
    rng = np.random.default_rng(5)
    for _ in range(50):
        r = rng.integers(0, 2, 7)
        assert (hm.syndrome(r) == (hm.H.astype(int) @ r) % 2).all()


# --------------------------------------------------------------- decode
def test_decode_no_error():
    for m in MESSAGES:
        out, _, pos, s = hm.decode_block(hm.encode_block(m))
        assert (out == m).all() and pos == -1 and s == 0

def test_decode_corrects_every_single_bit_error():
    for m in MESSAGES:
        cw = hm.encode_block(m)
        for i in range(7):
            r = cw.copy(); r[i] ^= 1
            out, corrected, pos, _ = hm.decode_block(r)
            assert pos == i and (out == m).all() and (corrected == cw).all()

def test_decode_two_errors_is_not_corrected():
    # edge case: 2 flips exceed the code's power (minimum distance 3)
    cw = hm.encode_block([1, 0, 0, 1]); r = cw.copy(); r[0] ^= 1; r[5] ^= 1
    out, _, _, _ = hm.decode_block(r)
    assert not (out == [1, 0, 0, 1]).all()

def test_decode_flat_array_roundtrip():
    bits = np.random.default_rng(6).integers(0, 2, 40).astype(np.uint8)
    cws, pad = hm.encode(bits)
    out, details = hm.decode(cws)
    assert (out[:40] == bits).all() and details == [] and pad == 0

def test_decode_empty():
    cws, _ = hm.encode(np.zeros(0, dtype=np.uint8))
    out, d = hm.decode(cws)
    assert len(out) == 0 and d == []


# ------------------------------------------------------------- subspace
def test_subspace_facts():
    f = hm.verify_subspace()
    assert f["num_codewords"] == 16 and f["dimension"] == 4
    assert f["contains_zero"] and f["closed_under_addition"] and f["closed_under_scalar_mult"]
    assert f["nullspace_of_H_equals_code"] and f["all_codewords_zero_syndrome"]
    assert f["min_distance"] == 3

def test_exactly_16_of_128_words_have_zero_syndrome():
    zero = [v for v in itertools.product((0, 1), repeat=7)
            if pack_bits(hm.syndrome(np.array(v, dtype=np.uint8))) == 0]
    assert len(zero) == 16
    assert {tuple(w) for w in hm.all_codewords().tolist()} == set(zero)
