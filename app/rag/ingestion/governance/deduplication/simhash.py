"""
SimHash fingerprinting utilities.

Used for:
- per-chunk near-duplicate fingerprints (metadata)
- optional cross-document near-duplicate dropping
"""

import hashlib
import re
from collections import Counter
from functools import lru_cache

_TOKEN_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")


@lru_cache(maxsize=16)
def _byte_vote_table(lane_bits: int) -> tuple[int, ...]:
    """Spread a byte's bits into eight independent unsigned vote counters."""
    return tuple(
        sum(((byte >> bit) & 1) << (bit * lane_bits) for bit in range(8))
        for byte in range(256)
    )


def simhash64(text: str) -> int:
    """
    Compute a 64-bit SimHash for a piece of text.

    Notes:
    - Tokenization is intentionally simple (alnum/CJK runs).
    - Hashing uses BLAKE2b truncated to 64 bits for stability across processes.
    """
    weights = Counter(match.group().casefold() for match in _TOKEN_RE.finditer(text))
    if not weights:
        return 0

    total_weight = sum(weights.values())
    # A lane can hold every positive vote without carrying into its neighbor.
    lane_bits = total_weight.bit_length()
    byte_votes = _byte_vote_table(lane_bits)
    votes = 0
    for tok, weight in weights.items():
        digest = hashlib.blake2b(tok.encode("utf-8", "ignore"), digest_size=8).digest()
        token_votes = 0
        for byte in digest:
            token_votes = (token_votes << (8 * lane_bits)) | byte_votes[byte]
        votes += token_votes * weight

    lane_mask = (1 << lane_bits) - 1
    out = 0
    for bit in range(64):
        positive_weight = (votes >> (bit * lane_bits)) & lane_mask
        if positive_weight * 2 >= total_weight:
            out |= 1 << bit
    return out


def hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def simhash64_hex(value: int) -> str:
    return f"{value & ((1 << 64) - 1):016x}"


__all__ = [
    "hamming_distance64",
    "simhash64",
    "simhash64_hex",
]
