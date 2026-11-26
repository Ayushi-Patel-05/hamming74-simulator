"""Error-rate experiment: bit error rate with and without Hamming(7,4)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from math_engine import gf2, hamming

_TABLE_ARR = np.array(hamming.TABLE.table, dtype=np.int64)   # syndrome int -> position or -1


def decode_vectorised(received):
    """Same maths as hamming.decode, for many blocks at once (used for big runs)."""
    received = np.asarray(received, dtype=np.uint8)
    S = gf2.matmul(received, gf2.transpose(hamming.H))      # (blocks, 3)
    s_int = S[:, 0].astype(np.int64) * 4 + S[:, 1] * 2 + S[:, 2]
    pos = _TABLE_ARR[s_int]
    fixed = received.copy()
    rows = np.nonzero(pos >= 0)[0]
    fixed[rows, pos[rows]] ^= 1
    return fixed[:, :4]


def bit_error_rates(p_values, n_blocks=20000, seed=0):
    """Return (p_values, uncoded_ber, coded_ber) measured by Monte-Carlo.

    Uncoded: 4 message bits per block cross the channel directly.
    Coded:   the same 4 bits are encoded to 7, cross the channel, are decoded.
    """
    rng = np.random.default_rng(seed)
    uncoded, coded = [], []
    for p in p_values:
        msg = rng.integers(0, 2, size=(n_blocks, 4), dtype=np.uint8)
        # without code
        rx_raw = msg ^ (rng.random(msg.shape) < p).astype(np.uint8)
        uncoded.append(float((rx_raw != msg).mean()))
        # with code
        cw = gf2.matmul(msg, hamming.G)
        rx = cw ^ (rng.random(cw.shape) < p).astype(np.uint8)
        dec = decode_vectorised(rx)
        coded.append(float((dec != msg).mean()))
    return np.array(p_values), np.array(uncoded), np.array(coded)


def theoretical_block_failure(p):
    """P(2 or more flips in a 7-bit block) = 1 - (1-p)^7 - 7 p (1-p)^6."""
    p = np.asarray(p, dtype=float)
    return 1 - (1 - p) ** 7 - 7 * p * (1 - p) ** 6


def make_plot(path=None, n_blocks=20000, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ps = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    p, unc, cod = bit_error_rates(ps, n_blocks, seed)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(p, unc, "o-", label="No code (measured)")
    ax[0].loglog(p, np.where(cod > 0, cod, np.nan), "s-", label="Hamming (7,4) (measured)")
    ax[0].loglog(p, p, "k--", lw=0.8, label="y = x")
    ax[0].set_xlabel("Channel bit-flip probability p")
    ax[0].set_ylabel("Message bit error rate")
    ax[0].set_title("Error rate with and without the code")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend()

    ax[1].plot(p, unc, "o-", label="No code")
    ax[1].plot(p, cod, "s-", label="Hamming (7,4)")
    ax[1].plot(p, theoretical_block_failure(p), ":", label="P(block has 2+ flips)")
    ax[1].set_xlabel("Channel bit-flip probability p")
    ax[1].set_ylabel("Error rate")
    ax[1].set_title("Linear scale: the code stops helping beyond p ≈ 0.25")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140)
    return fig, (p, unc, cod)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "report" / "error_rate_plot.png"
    out.parent.mkdir(exist_ok=True)
    _, (p, unc, cod) = make_plot(out)
    print(f"{'p':>7} {'no code':>9} {'hamming':>9}")
    for a, b, c in zip(p, unc, cod):
        print(f"{a:7.3f} {b:9.5f} {c:9.5f}")
    print("saved", out)
