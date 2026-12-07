"""Copy guard: GaugeLM writes its own sentences instead of replaying its training text.

A small model trained for long on a modest library learns stretches of it by heart, and when it writes it
can slide into one of those stretches and carry on word for word. The guard stops that while it writes,
and measures how much of a text is copied.

* **The index.** Every run of `n` tokens (8 by default, about five or six words) in the text it trained on
  is hashed into a Bloom filter: a bit array a few megabytes in size that answers "has this run appeared in
  the training text?" with no false "no", and rarely a false "yes".
* **While writing.** Before each next token is drawn, any candidate that would complete a run of `n` tokens
  found in the index is taken out of the running. GaugeLM can still use every word, every name and every
  short phrase of its library; it just cannot continue a copied run past `n - 1` tokens. A rare false
  "yes" only removes one candidate among many.
* **Measuring.** `copied_share(text)` is the share of a text's `n`-token runs that appear in the training
  text. Ordinary writing shares a few short runs with any library ("he said that he was"); a copied
  passage shares nearly all of them.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger(__name__)

FILE = "copyguard.npz"
N = 8
P = np.uint64(0x100000001B3)                      # the multiplier of the rolling hash (mod 2**64)
SEEDS = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5], dtype=np.uint64)
MIX = np.uint64(0xFF51AFD7ED558CCD)


def _hashes(tokens: np.ndarray, n: int) -> np.ndarray:
    """The hash of every run of n tokens, as one rolling polynomial: sum(t[i+j] * P**(n-1-j)) mod 2**64."""
    t = np.asarray(tokens, dtype=np.uint64) + np.uint64(1)
    if len(t) < n:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(len(t) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * P + t[j:len(t) - n + 1 + j]
    return h


class CopyGuard:
    def __init__(self, bits: np.ndarray, n: int = N, k: int = 3):
        self.bits = bits                         # packed bit array, a power of two in length (in bits)
        self.n = int(n)
        self.k = int(k)
        self.log2 = int(len(bits) * 8).bit_length() - 1
        self.shift = np.uint64(64 - self.log2)

    # -- making it
    @classmethod
    def build(cls, tokens: np.ndarray, n: int = N, k: int = 3, bits_per_run: int = 12) -> CopyGuard:
        """An index of every run of n tokens in `tokens`. About 12 bits a run: around 0.3% false "yes"."""
        size = 1 << max(16, int(np.ceil(np.log2(max(1, len(tokens)) * bits_per_run))))
        guard = cls(np.zeros(size // 8, dtype=np.uint8), n, k)
        for start in range(0, max(1, len(tokens)), 4_000_000):     # in pieces, so a large library needs little memory
            piece = tokens[start:start + 4_000_000 + n - 1]
            guard._add(_hashes(piece, n))
        return guard

    def _where(self, h: np.ndarray) -> list[np.ndarray]:
        with np.errstate(over="ignore"):
            return [((h ^ SEEDS[i]) * MIX) >> self.shift for i in range(self.k)]

    def _add(self, h: np.ndarray) -> None:
        for idx in self._where(h):
            idx = np.unique(idx.astype(np.int64))
            byte = idx >> 3
            val = (np.uint8(1) << (idx & 7).astype(np.uint8)).astype(np.uint8)
            starts = np.flatnonzero(np.r_[True, byte[1:] != byte[:-1]])      # one OR per byte, not one per bit
            self.bits[byte[starts]] |= np.bitwise_or.reduceat(val, starts)

    def seen(self, h: np.ndarray) -> np.ndarray:
        """For each hash, whether that run is in the training text (rarely a false yes, never a false no)."""
        ok = np.ones(len(h), dtype=bool)
        for idx in self._where(np.asarray(h, dtype=np.uint64)):
            idx = idx.astype(np.int64)
            ok &= (self.bits[idx >> 3] >> (idx & 7).astype(np.uint8)) & 1 == 1
        return ok

    # -- while writing
    def blocked(self, recent: list[int], candidates: np.ndarray) -> np.ndarray:
        """Which candidate next tokens would complete a copied run of n tokens after `recent`."""
        if len(recent) < self.n - 1 or len(candidates) == 0:
            return np.zeros(len(candidates), dtype=bool)
        head = np.asarray(recent[-(self.n - 1):], dtype=np.uint64) + np.uint64(1)
        base = np.uint64(0)
        with np.errstate(over="ignore"):
            for t in head:
                base = base * P + t
            h = base * P + (np.asarray(candidates, dtype=np.uint64) + np.uint64(1))
        return self.seen(h)

    # -- measuring
    def copied_share(self, tokens: list[int]) -> float:
        h = _hashes(np.asarray(tokens), self.n)
        return float(self.seen(h).mean()) if len(h) else 0.0

    # -- keeping it
    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / FILE
        np.savez_compressed(path, bits=self.bits, n=self.n, k=self.k)
        return path

    @classmethod
    def load(cls, directory: str | Path) -> Optional[CopyGuard]:
        try:
            d = np.load(Path(directory) / FILE)
            return cls(d["bits"], int(d["n"]), int(d["k"]))
        except (OSError, KeyError, ValueError):
            return None


def build_for(trainer_dir: str | Path, tokens: np.ndarray) -> Optional[CopyGuard]:
    """Build and keep the guard for the text a model was just trained on."""
    try:
        guard = CopyGuard.build(np.asarray(tokens))
        guard.save(trainer_dir)
        return guard
    except Exception as e:  # a missing guard means only that copying is not blocked; never stop training over it
        log.warning("could not build the copy guard: %s", e)
        return None


def describe(share: float) -> str:
    if share < 0.08:
        return f"its own writing ({share:.0%} of its 8-piece runs also appear in its training text, as ordinary phrases do)"
    if share < 0.3:
        return f"mostly its own, with some familiar phrases ({share:.0%} of its runs appear in its training text)"
    return f"largely copied from its training text ({share:.0%} of its runs appear there)"


def copied_from(text: str, tok: Any, guard: Optional[CopyGuard]) -> Optional[float]:
    if guard is None or not text.strip():
        return None
    return guard.copied_share(tok.encode(text))
