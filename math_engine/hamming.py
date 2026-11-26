"""Hamming (7,4) code built from matrices over GF(2).

    G = [ I4 | P ]      (4 x 7)   codeword c = m G
    H = [ P^T | I3 ]    (3 x 7)   syndrome  s = H r^T

Because G H^T = P + P = 0 (mod 2), every codeword satisfies H c^T = 0, so the
code C = row space of G = null space of H, a 4-dimensional subspace of GF(2)^7.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from math_engine import gf2
from ds.bitops import SyndromeTable, pack_bits, split_nibbles

P = np.array([[1, 1, 0],
              [1, 0, 1],
              [0, 1, 1],
              [1, 1, 1]], dtype=np.uint8)

G = np.hstack([np.eye(4, dtype=np.uint8), P])           # 4 x 7
H = np.hstack([gf2.transpose(P), np.eye(3, dtype=np.uint8)])  # 3 x 7

TABLE = SyndromeTable(H)


def encode_block(m):
    """Encode one 4-bit message vector into a 7-bit codeword: m G."""
    m = np.asarray(m, dtype=np.uint8)
    if m.shape != (4,):
        raise ValueError("a message block must have exactly 4 bits")
    return gf2.matmul(m, G)


def syndrome(r):
    """Syndrome H r^T as a length-3 bit vector."""
    r = np.asarray(r, dtype=np.uint8)
    if r.shape != (7,):
        raise ValueError("a received word must have exactly 7 bits")
    return gf2.matmul(H, r)


def decode_block(r):
    """Syndrome-decode a 7-bit word.

    Returns (message4, corrected_word7, error_position, syndrome_int).
    error_position is -1 when the syndrome is zero.
    """
    s = syndrome(r)
    s_int = pack_bits(s)
    pos = TABLE.lookup(s_int)
    corrected = np.asarray(r, dtype=np.uint8).copy()
    if pos >= 0:
        corrected[pos] ^= 1
    return corrected[:4].copy(), corrected, pos, s_int


def encode(bits):
    """Encode a flat bit array. Returns (codewords[blocks,7], pad_bits)."""
    blocks = split_nibbles(bits)
    pad = (-len(np.asarray(bits))) % 4
    if len(blocks) == 0:
        return np.zeros((0, 7), dtype=np.uint8), 0
    return gf2.matmul(blocks, G), pad


def decode(received):
    """Decode an array of received words (blocks x 7).

    Returns (message_bits_flat, details) where details is a list of
    (block_index, error_position, syndrome_int) for blocks with a non-zero syndrome.
    """
    received = np.asarray(received, dtype=np.uint8)
    out = []
    details = []
    for i, r in enumerate(received):
        m, _, pos, s_int = decode_block(r)
        out.append(m)
        if s_int != 0:
            details.append((i, pos, s_int))
    if not out:
        return np.zeros(0, dtype=np.uint8), details
    return np.concatenate(out), details


# ------------------------------------------------ subspace demonstration
def all_codewords():
    """The 16 codewords: m G for every 4-bit m."""
    words = []
    for k in range(16):
        m = np.array([(k >> (3 - i)) & 1 for i in range(4)], dtype=np.uint8)
        words.append(encode_block(m))
    return np.array(words, dtype=np.uint8)


def verify_subspace():
    """Check, by exhaustive computation, that the code is a subspace.

    Returns a dict of named boolean / numeric facts (used by tests, UI, report).
    """
    words = all_codewords()
    cw_set = {tuple(int(x) for x in w) for w in words}
    zero = tuple([0] * 7)

    contains_zero = zero in cw_set
    closed_add = all(
        tuple(int(x) for x in gf2.add(np.array(a), np.array(b))) in cw_set
        for a in cw_set for b in cw_set
    )
    closed_scalar = all(
        tuple(int(x) for x in gf2.scalar_mul(c, np.array(a))) in cw_set
        for a in cw_set for c in (0, 1)
    )
    dimension = gf2.rank(G)
    # every codeword has zero syndrome
    all_zero_syndrome = all(pack_bits(syndrome(w)) == 0 for w in words)
    # null space of H computed from scratch equals the code
    ns = gf2.nullspace(H)
    null_equals_code = gf2.span(ns) == cw_set
    weights = [int(w.sum()) for w in words if w.any()]
    return {
        "num_codewords": len(cw_set),
        "contains_zero": contains_zero,
        "closed_under_addition": closed_add,
        "closed_under_scalar_mult": closed_scalar,
        "dimension": dimension,
        "nullspace_dimension": ns.shape[0],
        "all_codewords_zero_syndrome": all_zero_syndrome,
        "nullspace_of_H_equals_code": null_equals_code,
        "min_distance": min(weights),
    }
