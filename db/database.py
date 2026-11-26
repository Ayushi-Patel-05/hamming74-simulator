"""SQLite access layer for the simulator."""
import sqlite3
from pathlib import Path

DB_DIR = Path(__file__).resolve().parent
DEFAULT_DB = DB_DIR / "hamming.db"
SCHEMA = DB_DIR / "schema.sql"


def connect(path=None):
    conn = sqlite3.connect(str(path or DEFAULT_DB))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA.read_text())
    return conn


def insert_message(conn, text, num_bits, num_blocks):
    cur = conn.execute(
        "INSERT INTO messages (text, num_bits, num_blocks) VALUES (?, ?, ?)",
        (text, int(num_bits), int(num_blocks)))
    conn.commit()
    return cur.lastrowid


def insert_transmission(conn, message_id, r):
    """`r` is a SimulationResult (see app/simulator.py)."""
    cur = conn.execute(
        """INSERT INTO transmissions
           (message_id, error_rate, rng_seed, received_text, corrected_text,
            bits_flipped, blocks_with_errors, blocks_corrected, blocks_miscorrected,
            raw_bit_errors, residual_bit_errors)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (message_id, r.error_rate, r.seed, r.received_text, r.corrected_text,
         r.bits_flipped, r.blocks_with_errors, r.blocks_corrected,
         r.blocks_miscorrected, r.raw_bit_errors, r.residual_bit_errors))
    tid = cur.lastrowid
    conn.executemany(
        """INSERT INTO error_log
           (transmission_id, block_index, flips_in_block, syndrome, error_position, outcome)
           VALUES (?,?,?,?,?,?)""",
        [(tid, e["block"], e["flips"], e["syndrome"], e["position"], e["outcome"])
         for e in r.log])
    conn.commit()
    return tid


def recent_transmissions(conn, limit=20):
    return conn.execute(
        """SELECT t.transmission_id, m.text, t.error_rate, t.bits_flipped,
                  t.raw_bit_errors, t.residual_bit_errors, t.created_at
           FROM transmissions t JOIN messages m USING (message_id)
           ORDER BY t.transmission_id DESC LIMIT ?""", (limit,)).fetchall()


def error_log_for(conn, transmission_id):
    return conn.execute(
        """SELECT block_index, flips_in_block, syndrome, error_position, outcome
           FROM error_log WHERE transmission_id = ? ORDER BY block_index""",
        (transmission_id,)).fetchall()


def syndrome_histogram(conn):
    return conn.execute(
        """SELECT syndrome, error_position, COUNT(*) AS times_seen
           FROM error_log WHERE syndrome <> 0
           GROUP BY syndrome, error_position ORDER BY syndrome""").fetchall()
