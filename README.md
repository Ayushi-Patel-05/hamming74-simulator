# Project 19: Hamming (7,4) Error-Correcting Code Simulator

A communication simulator built on linear algebra over GF(2). Type a message; the app converts it to bits, splits it into 4-bit blocks, encodes each block as a 7-bit codeword with a generator matrix, sends it through a noisy channel, and corrects single-bit errors using a parity-check matrix and syndrome decoding. Every transmission is logged to SQLite.

## Problem statement
Data gets corrupted in memory and over noisy links (WiFi, satellite). Error-correcting codes add redundant bits so the receiver can detect and fix errors without a resend. Hamming (7,4) (1950) fixes any single-bit error per 7-bit block.

## Linear algebra used
| Concept | Where | Why it works |
|---|---|---|
| Vector space over GF(2) | bits are vectors, addition is XOR | 1 + 1 = 0, so every vector is its own inverse |
| Matrix product | `codeword = message · G` | encoding is a linear map GF(2)^4 → GF(2)^7 |
| Subspace, dimension | 16 codewords = 2^4 | rank(G) = 4, so the code is a 4-dim subspace of GF(2)^7 |
| Null space | code = null(H) | G·Hᵀ = 0, so H·c = 0 for every codeword |
| Syndrome | `s = H·r` | for one flipped bit i, `s = column i of H`; the columns are distinct and non-zero, so s names the bit |

G = [I₄ | P], H = [Pᵀ | I₃], with P = [[1,1,0],[1,0,1],[0,1,1],[1,1,1]].

## Setup and run
```bash
pip install numpy matplotlib streamlit pandas pytest
streamlit run app/streamlit_app.py      # interactive simulator
python -m app.experiments               # regenerates report/error_rate_plot.png
python -m pytest -v                     # 57 tests
```
The database file `db/hamming.db` is created automatically on first run from `db/schema.sql`.

## Structure
```
math_engine/gf2.py       from scratch: mod-2 add, matmul, RREF, rank, null space, span
math_engine/hamming.py   from scratch: G, H, encode, syndrome, decode, subspace verification
ds/bitops.py             bit manipulation, nibble arrays, syndrome -> position lookup table
db/                      schema.sql, queries.sql, database.py (messages, transmissions, error_log)
app/                     simulator.py, experiments.py (plot), streamlit_app.py (UI)
tests/                   57 tests + validation_results.txt
report/                  final report PDF + error_rate_plot.png
```

## Results (measured, 20,000 blocks per point)
| flip prob p | no code | Hamming (7,4) |
|---|---|---|
| 0.01 | 0.0102 | 0.0009 |
| 0.05 | 0.0512 | 0.0195 |
| 0.10 | 0.0992 | 0.0679 |
| 0.20 | 0.2029 | 0.1912 |
| 0.30 | 0.2983 | 0.3234 |

The code helps clearly at low noise; above p ≈ 0.25 it is no better than sending the bits raw.

## Limitations
- Corrects only one flipped bit per 7-bit block. Two flips are miscorrected; three or more can land on another codeword (undetected). Both are labelled in `error_log`.
- Channel model is a binary symmetric channel (independent flips). Real channels often have burst errors.
- The coded stream is 7/4 = 1.75x longer; the comparison is per message bit, not per transmitted bit.
- Points where no error occurred in the Monte-Carlo run are not drawn on the log plot.

## Academic integrity
From-scratch code: `math_engine/` and `ds/`. numpy.linalg is used only in tests for validation. Declare any AI assistance in the final report before submission.
