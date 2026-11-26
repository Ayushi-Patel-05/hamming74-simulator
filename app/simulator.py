"""Communication simulator: text -> bits -> Hamming(7,4) -> noisy channel -> decode."""
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from math_engine import hamming
from ds.bitops import text_to_bits, bits_to_text, split_nibbles, pack_bits


@dataclass
class SimulationResult:
    original_text: str
    received_text: str          # sent WITHOUT the code through the same noisy channel
    corrected_text: str         # sent WITH Hamming(7,4), then decoded
    error_rate: float
    seed: int
    num_bits: int
    num_blocks: int
    bits_flipped: int = 0
    blocks_with_errors: int = 0
    blocks_corrected: int = 0
    blocks_miscorrected: int = 0
    raw_bit_errors: int = 0
    residual_bit_errors: int = 0
    log: list = field(default_factory=list)


def binary_symmetric_channel(bits, p, rng):
    """Flip each bit independently with probability p.  Returns (noisy, flip_mask)."""
    bits = np.asarray(bits, dtype=np.uint8)
    flips = (rng.random(bits.shape) < p).astype(np.uint8)
    return bits ^ flips, flips


def simulate(text, error_rate, seed=None):
    if not 0.0 <= error_rate <= 1.0:
        raise ValueError("error_rate must be between 0 and 1")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 31))
    rng = np.random.default_rng(seed)

    bits = text_to_bits(text)
    n = len(bits)
    blocks = split_nibbles(bits)

    # ---- without the code: the 4-bit blocks cross the channel as they are
    raw_rx, _ = binary_symmetric_channel(blocks, error_rate, rng)
    raw_bits = raw_rx.reshape(-1)[:n]

    # ---- with the code
    codewords, _ = hamming.encode(bits)
    received, flips = binary_symmetric_channel(codewords, error_rate, rng)
    decoded, _ = hamming.decode(received)
    decoded = decoded[:n]

    res = SimulationResult(
        original_text=text,
        received_text=bits_to_text(raw_bits),
        corrected_text=bits_to_text(decoded),
        error_rate=error_rate, seed=seed, num_bits=n, num_blocks=len(blocks),
        bits_flipped=int(flips.sum()),
        raw_bit_errors=int((raw_bits != bits).sum()),
        residual_bit_errors=int((decoded != bits).sum()),
    )

    for i, (r, f) in enumerate(zip(received, flips)):
        k = int(f.sum())
        s_int = pack_bits(hamming.syndrome(r))
        if k == 0 and s_int == 0:
            continue
        pos = hamming.TABLE.lookup(s_int)
        if k == 1:
            outcome = "corrected"
        elif s_int == 0:
            outcome = "undetected"      # 3+ flips landed on another codeword
        else:
            outcome = "miscorrected"    # 2+ flips: decoder 'fixed' the wrong bit
        res.blocks_with_errors += 1
        if outcome == "corrected":
            res.blocks_corrected += 1
        else:
            res.blocks_miscorrected += 1
        res.log.append({"block": i, "flips": k, "syndrome": s_int,
                        "position": None if pos < 0 else int(pos),
                        "outcome": outcome})
    return res
