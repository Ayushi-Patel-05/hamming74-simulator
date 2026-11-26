"""Data-structure layer: bit manipulation, arrays and the syndrome lookup table.

Complexities (n = number of bits / blocks)
- pack_bits / unpack_bits ............ O(n)
- flip_bit, popcount (<= 8 bits) ..... O(1)
- SyndromeTable.lookup ............... O(1)  (array indexed by 3-bit syndrome)
- SyndromeTable construction ......... O(7) = O(1) for the fixed (7,4) code
"""
import numpy as np


# ---------------------------------------------------------------- bit tricks
def text_to_bits(text):
    """UTF-8 encode text and return a flat uint8 array of bits (MSB first)."""
    data = text.encode("utf-8")
    if not data:
        return np.zeros(0, dtype=np.uint8)
    arr = np.frombuffer(data, dtype=np.uint8)
    bits = np.zeros(len(arr) * 8, dtype=np.uint8)
    for k in range(8):
        bits[k::8] = (arr >> (7 - k)) & 1
    return bits


def bits_to_text(bits):
    """Inverse of text_to_bits.  Invalid UTF-8 (after noise) shows as U+FFFD."""
    bits = np.asarray(bits, dtype=np.uint8)
    n = len(bits) - (len(bits) % 8)
    if n == 0:
        return ""
    bits = bits[:n]
    out = np.zeros(n // 8, dtype=np.uint8)
    for k in range(8):
        out |= (bits[k::8] << (7 - k)).astype(np.uint8)
    return out.tobytes().decode("utf-8", errors="replace")


def split_nibbles(bits):
    """Pad with zeros to a multiple of 4 and reshape to (blocks, 4)."""
    bits = np.asarray(bits, dtype=np.uint8)
    pad = (-len(bits)) % 4
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return bits.reshape(-1, 4)


def pack_bits(bits):
    """Pack a bit vector (MSB first) into a Python int."""
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def unpack_bits(value, width):
    """Unpack an int into `width` bits (MSB first)."""
    return np.array([(value >> (width - 1 - i)) & 1 for i in range(width)],
                    dtype=np.uint8)


def flip_bit(value, position, width):
    """Flip bit `position` (0 = leftmost) of a width-bit integer with XOR."""
    return value ^ (1 << (width - 1 - position))


def popcount(value):
    """Number of 1 bits (Brian Kernighan's trick)."""
    count = 0
    while value:
        value &= value - 1
        count += 1
    return count


def hamming_distance(a, b):
    """Number of differing bits between two ints."""
    return popcount(a ^ b)


# --------------------------------------------------------- syndrome lookup
class SyndromeTable:
    """Array mapping a 3-bit syndrome (as int 0..7) to the error position.

    Entry 0 -> -1 (no error).  Entry s -> i if column i of H, read as a
    binary number, equals s.  Built from H, not hard-coded.
    """

    def __init__(self, H):
        H = np.asarray(H, dtype=np.uint8)
        r, n = H.shape
        self.r, self.n = r, n
        self.table = [-1] * (1 << r)          # plain Python list used as an array
        for col in range(n):
            s = pack_bits(H[:, col])
            if self.table[s] != -1:
                raise ValueError("columns of H are not distinct: not single-error correcting")
            self.table[s] = col
        if self.table[0] != -1:
            raise ValueError("H has a zero column")

    def lookup(self, syndrome_int):
        return self.table[syndrome_int]
