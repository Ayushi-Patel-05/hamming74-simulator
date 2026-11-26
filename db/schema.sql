-- Hamming (7,4) communication simulator: SQLite schema
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS messages (
    message_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    text        TEXT    NOT NULL,
    num_bits    INTEGER NOT NULL CHECK (num_bits >= 0),
    num_blocks  INTEGER NOT NULL CHECK (num_blocks >= 0),
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS transmissions (
    transmission_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id             INTEGER NOT NULL REFERENCES messages(message_id) ON DELETE CASCADE,
    error_rate             REAL    NOT NULL CHECK (error_rate >= 0 AND error_rate <= 1),
    rng_seed               INTEGER,
    received_text          TEXT    NOT NULL,   -- decoded WITHOUT the code (raw channel output)
    corrected_text         TEXT    NOT NULL,   -- decoded WITH Hamming correction
    bits_flipped           INTEGER NOT NULL,   -- channel flips over all 7-bit codewords
    blocks_with_errors     INTEGER NOT NULL,
    blocks_corrected       INTEGER NOT NULL,   -- exactly 1 flip, fixed
    blocks_miscorrected    INTEGER NOT NULL,   -- 2+ flips, decoder made a wrong guess or missed it
    raw_bit_errors         INTEGER NOT NULL,   -- message-bit errors with no code
    residual_bit_errors    INTEGER NOT NULL,   -- message-bit errors after decoding
    created_at             TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS error_log (
    log_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    transmission_id  INTEGER NOT NULL REFERENCES transmissions(transmission_id) ON DELETE CASCADE,
    block_index      INTEGER NOT NULL,
    flips_in_block   INTEGER NOT NULL,         -- true number of flipped bits (known to the simulator)
    syndrome         INTEGER NOT NULL,         -- 0..7
    error_position   INTEGER,                  -- position the decoder corrected, NULL if syndrome = 0
    outcome          TEXT    NOT NULL CHECK (outcome IN ('corrected', 'miscorrected', 'undetected'))
);

CREATE INDEX IF NOT EXISTS idx_trans_message ON transmissions(message_id);
CREATE INDEX IF NOT EXISTS idx_log_trans     ON error_log(transmission_id);
