"""Fitting GaugeLM's training into the memory it has, instead of stopping with "out of memory".

Most of the memory training takes is not the weights but the working copies made on the way through
the model: for each layer, every passage in the batch keeps its attention table (passage length x
passage length x heads), and the last layer's guesses over the whole vocabulary. Those grow with the
number of passages trained on at once (the batch). So when the memory runs out:

1. Halve the batch and do twice as many batches before each update (gradient accumulation). Each update
   still learns from the same amount of text, so the learning is the same; it is only slower.
2. Down to one passage at a time. If even that does not fit within the capacity limit's share of the
   graphics card's memory, allow GaugeLM up to 90% of the card while it trains, and say so. The share of
   time it may keep the card busy is not changed.
3. If one passage at a time does not fit in the whole card either, stop with a sentence that says what to
   do (shrink GaugeLM, or train it on the processor), not a library's error.

What fitted is remembered (`memory_fit.json` beside the model), so the next session starts there instead
of running out of memory again first.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger(__name__)

FIT_FILE = "memory_fit.json"
LIFT_TO = 0.9                    # the share of the card GaugeLM may take when its usual share cannot hold one passage


class NotEnoughMemory(RuntimeError):
    """Training cannot fit in this device's memory even one passage at a time."""


def is_out_of_memory(e: BaseException) -> bool:
    """CuPy's out-of-memory error (and CUDA's, cuBLAS's), or numpy's on the processor."""
    if isinstance(e, MemoryError):
        return True
    name = type(e).__name__
    text = str(e).lower()
    return name == "OutOfMemoryError" or "out of memory" in text or "cudaerrormemoryallocation" in text \
        or "cublas_status_alloc_failed" in text


def free(xp: Any) -> None:
    """Give the memory the failed attempt took back to the card, so the next try starts clean."""
    if xp is np:
        return
    try:
        xp.get_default_memory_pool().free_all_blocks()
        xp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception as e:
        log.debug("could not free graphics memory: %s", e)


def card_bytes(xp: Any) -> tuple[float, float]:
    """(free, total) bytes on the current graphics card, or (0, 0) when they cannot be read."""
    if xp is np:
        return 0.0, 0.0
    try:
        f, t = xp.cuda.Device().mem_info
        return float(f), float(t)
    except Exception:
        return 0.0, 0.0


def pool_limit(xp: Any) -> float:
    """The cap on GaugeLM's share of graphics memory, in bytes; 0 when there is none."""
    if xp is np:
        return 0.0
    try:
        return float(xp.get_default_memory_pool().get_limit())
    except Exception:
        return 0.0


def lift(xp: Any) -> Optional[str]:
    """Allow GaugeLM up to LIFT_TO of the card, when its share is less than that. Returns what was done, in words,
    or None when there was nothing to lift."""
    cap = pool_limit(xp)
    _, total = card_bytes(xp)
    if not cap or not total or cap >= LIFT_TO * total * 0.99:
        return None
    try:
        xp.get_default_memory_pool().set_limit(fraction=LIFT_TO)
    except Exception as e:
        log.warning("could not raise GaugeLM's share of graphics memory: %s", e)
        return None
    return (f"GaugeLM needs more than its share of the graphics card's memory ({cap / 1e9:.1f} GB under the capacity limit) "
            f"even one passage at a time, so it was allowed up to {LIFT_TO:.0%} of the card ({LIFT_TO * total / 1e9:.1f} GB) "
            "while it trains. How much of the time it keeps the card busy is still limited.")


def too_big(xp: Any, n_params: int, block: int) -> NotEnoughMemory:
    _, total = card_bytes(xp)
    where = f"the graphics card's {total / 1e9:.1f} GB" if total else ("this computer's memory" if xp is np else "the graphics card")
    return NotEnoughMemory(
        f"GaugeLM at this size ({n_params / 1e6:.0f} million weights, reading {block} pieces at a time) does not fit in "
        f"{where} for training, even one passage at a time. Shrink GaugeLM (Change the AI, Shrink GaugeLM), or train it on "
        "the processor instead (Switches, Devices: switch the graphics card off), which is slower but uses the computer's "
        "main memory.")


def remembered(directory: Path, n_params: int, block: int, on_gpu: bool) -> dict[str, Any]:
    """What fitted last time for this model on this kind of device: {'batch', 'lifted'}, or {}."""
    try:
        d = json.loads((Path(directory) / FIT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if d.get("n_params") != n_params or d.get("block") != block or bool(d.get("gpu")) != on_gpu:
        return {}                                    # grown, shrunk or moved: what fitted before says nothing now
    return {"batch": int(d.get("batch") or 0), "lifted": bool(d.get("lifted"))}


def remember(directory: Path, n_params: int, block: int, on_gpu: bool, batch: int, lifted: bool) -> None:
    try:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / FIT_FILE).write_text(json.dumps({"n_params": n_params, "block": block, "gpu": on_gpu,
                                                            "batch": int(batch), "lifted": bool(lifted)}), encoding="utf-8")
    except OSError as e:
        log.warning("could not remember what fitted in memory: %s", e)
