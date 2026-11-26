"""Tests for ds/bitops.py, db/database.py and the simulator."""
import numpy as np
import pytest
from ds import bitops as b
from math_engine import hamming as hm
from db import database as db
from app.simulator import simulate
from app.experiments import decode_vectorised, bit_error_rates


# ----------------------------------------------------------- text <-> bits
def test_text_bits_roundtrip_ascii_and_unicode():
    for s in ["Hi", "Hamming (7,4)!", "नमस्ते", "é✓"]:
        assert b.bits_to_text(b.text_to_bits(s)) == s

def test_text_bits_empty():
    assert len(b.text_to_bits("")) == 0 and b.bits_to_text([]) == ""

def test_text_bits_vs_numpy_unpackbits():
    s = "Linear Algebra"
    assert (b.text_to_bits(s) == np.unpackbits(np.frombuffer(s.encode(), dtype=np.uint8))).all()


# ----------------------------------------------------------------- nibbles
def test_split_nibbles_pads():
    assert b.split_nibbles([1, 0, 1]).tolist() == [[1, 0, 1, 0]]

def test_split_nibbles_exact_and_empty():
    assert b.split_nibbles([1, 1, 1, 1, 0, 0, 0, 0]).shape == (2, 4)
    assert b.split_nibbles([]).shape == (0, 4)

def test_split_nibbles_vs_reshape():
    x = np.random.default_rng(0).integers(0, 2, 32)
    assert (b.split_nibbles(x) == x.reshape(-1, 4)).all()


# ------------------------------------------------------ pack / flip / count
def test_pack_unpack_roundtrip():
    for v in range(128):
        assert b.pack_bits(b.unpack_bits(v, 7)) == v

def test_flip_bit():
    assert b.flip_bit(0b0000000, 0, 7) == 0b1000000
    assert b.flip_bit(0b1111111, 6, 7) == 0b1111110

def test_popcount_vs_builtin():
    for v in [0, 1, 255, 0b1011011]:
        assert b.popcount(v) == bin(v).count("1")
    assert b.hamming_distance(0b1010, 0b0110) == 2


# ----------------------------------------------------------- lookup table
def test_syndrome_table_all_columns_mapped():
    for col in range(7):
        assert hm.TABLE.lookup(b.pack_bits(hm.H[:, col])) == col

def test_syndrome_table_zero_means_no_error():
    assert hm.TABLE.lookup(0) == -1

def test_syndrome_table_rejects_bad_H():
    with pytest.raises(ValueError):
        b.SyndromeTable(np.array([[1, 1], [0, 0]]))      # repeated column


# --------------------------------------------------------------- simulator
def test_simulate_zero_noise_is_perfect():
    r = simulate("Hello", 0.0, seed=1)
    assert r.received_text == r.corrected_text == "Hello" and r.bits_flipped == 0 and r.log == []

def test_simulate_is_reproducible():
    a, c = simulate("Hamming", 0.05, seed=42), simulate("Hamming", 0.05, seed=42)
    assert a.corrected_text == c.corrected_text and a.bits_flipped == c.bits_flipped

def test_simulate_single_flip_blocks_are_always_corrected():
    for seed in range(30):
        r = simulate("Test message", 0.01, seed=seed)
        for e in r.log:
            if e["flips"] == 1:
                assert e["outcome"] == "corrected"
        if all(e["flips"] <= 1 for e in r.log):
            assert r.residual_bit_errors == 0

def test_simulate_rejects_bad_rate():
    with pytest.raises(ValueError):
        simulate("x", 1.5)

def test_simulate_empty_message():
    r = simulate("", 0.1, seed=0)
    assert r.corrected_text == "" and r.num_blocks == 0


# -------------------------------------------------------------- vectorised
def test_vectorised_decoder_matches_scalar_decoder():
    rng = np.random.default_rng(9)
    rx = rng.integers(0, 2, (300, 7)).astype(np.uint8)
    scalar, _ = hm.decode(rx)
    assert (decode_vectorised(rx).reshape(-1) == scalar).all()

def test_code_beats_no_code_at_low_noise():
    p, unc, cod = bit_error_rates([0.01, 0.02], n_blocks=20000, seed=1)
    assert (cod < unc).all()


# ---------------------------------------------------------------- database
def test_database_roundtrip(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    r = simulate("Database test", 0.1, seed=3)
    mid = db.insert_message(conn, r.original_text, r.num_bits, r.num_blocks)
    tid = db.insert_transmission(conn, mid, r)
    rows = db.recent_transmissions(conn)
    assert len(rows) == 1 and rows[0]["text"] == "Database test"
    assert len(db.error_log_for(conn, tid)) == len(r.log)

def test_database_foreign_key_enforced(tmp_path):
    import sqlite3
    conn = db.connect(tmp_path / "t.db")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO error_log (transmission_id, block_index, flips_in_block, syndrome, outcome)"
                     " VALUES (999, 0, 1, 1, 'corrected')")

def test_database_empty_history(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    assert db.recent_transmissions(conn) == [] and db.syndrome_histogram(conn) == []
