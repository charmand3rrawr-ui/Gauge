"""Watching GaugeLM learn: what a training session is doing, how far it has got, and what it has learned.

The training runs in the background; Studio's training window asks `TrainingView.snapshot()` once a
second and draws what it gets. The view is fed from three places:

* the school (`school.session`'s progress): which teacher is teaching, how many lessons of how many,
  and the newest lesson itself;
* the trainer's progress after each evaluation: step, loss on what it trains on, loss on text it has
  never trained on, speed;
* the trainer's watcher, which is handed the model as it is at that moment. Every few minutes (and when
  asked) the watcher has it continue the same opening line, so the samples show its writing changing.

It also says, in sentences, what the session has done to it: how unsure it is about text it has never
seen, now and at the start; what it was taught; its tutor's marks; how its checked chapters are marked.
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

SAMPLE_SECONDS = 180.0          # how often the model is asked to write a sample while it trains
SAMPLE_TOKENS = 60
KINDS = {"lesson": "practice scene", "word": "word explained", "correct": "corrected passage"}


def opening_line(texts: list[str], words: int = 14) -> str:
    """A fixed opening for the samples: the start of a sentence from the library, so it is the kind of
    text GaugeLM learns from. The same one is used all session, so the samples can be compared."""
    for t in texts:
        for para in t.split("\n"):
            ws = para.split()
            if len(ws) >= words * 2 and not para.lstrip().startswith(("#", "<")):
                return " ".join(ws[:words])
    return "The door at the end of the corridor was open, and"


def sample(model: Any, tok: Any, opening: str, tokens: int = SAMPLE_TOKENS) -> str:
    """What the model writes after `opening`, with a fixed random seed so that only what it has learned changes."""
    ids = tok.encode(opening)[-(model.cfg.block_size - tokens - 1):]
    out = model.generate(ids, max_new_tokens=tokens, temperature=0.7, top_k=40, top_p=0.95,
                         rng=np.random.default_rng(7))
    return tok.decode(out[len(ids):]).strip()


def choices(loss: Optional[float]) -> Optional[float]:
    """A loss as 'how many next pieces it is hesitating between' (its exponential): easier to picture."""
    if loss is None or not isinstance(loss, (int, float)) or math.isnan(loss):
        return None
    return math.exp(min(30.0, float(loss)))


def _minutes(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


class TrainingView:
    """The state of the current (or last) training session, safe to read from the window's thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._want_sample = threading.Event()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.s: dict[str, Any] = {
                "running": False, "phase": "Not training", "detail": "", "started": None, "ended": None, "minutes": None,
                "pass_steps": 0, "first_step": None, "pass_start": None, "step": 0, "history": [], "rate": None,
                "tokens_seen": 0, "lessons": [], "taught": {}, "teacher": "", "teach_done": 0, "teach_want": 0,
                "opening": "", "before": None, "samples": [], "result": "", "first_val": None, "last_sample_at": 0.0,
                "words": [], "marks": [], "curve": [], "library_only": None, "chapters": 0, "examples": 0, "switches": [],
            }
        self._learned_at = 0.0
        self._learned: list[str] = []

    # -- fed by the session
    def begin(self, minutes: Optional[float], pass_steps: int, step: int, opening: str) -> None:
        self.reset()
        with self._lock:
            self.s.update(running=True, phase="Getting ready", started=time.time(), minutes=minutes, pass_steps=int(pass_steps),
                          step=int(step), first_step=int(step), pass_start=int(step), opening=opening)

    def phase(self, name: str, detail: str = "") -> None:
        with self._lock:
            self.s["phase"], self.s["detail"] = name, detail

    def before(self, text: Optional[str]) -> None:
        with self._lock:
            self.s["before"] = text

    def lesson(self, rec: dict[str, Any]) -> None:
        """A school session's progress: who teaches, how far it has got, and the newest lesson."""
        with self._lock:
            self.s["teacher"] = str(rec.get("teacher", ""))
            self.s["teach_done"], self.s["teach_want"] = int(rec.get("done", 0)), int(rec.get("want", 0))
            self.s["taught"] = {k: int(rec.get(k, 0)) for k in ("answers", "tutored", "lessons", "words")}
            latest = rec.get("latest") or {}
            if latest and (not self.s["lessons"] or self.s["lessons"][-1] != latest):
                self.s["lessons"] = (self.s["lessons"] + [dict(latest)])[-30:]
                if latest.get("word"):
                    self.s["words"].append(latest["word"])
                if latest.get("mark") is not None:
                    self.s["marks"].append(float(latest["mark"]))
            self.s["phase"] = "Being taught"
            self.s["detail"] = f"{self.s['teacher']} is teaching it: lesson {self.s['teach_done']} of {self.s['teach_want']}."

    def step(self, rec: dict[str, Any]) -> None:
        with self._lock:
            st = int(rec.get("step", 0))
            point = {"step": st, "loss": rec.get("loss"), "val": rec.get("val_loss"), "at": time.time()}
            self.s["history"] = (self.s["history"] + [point])[-600:]
            if self.s["first_val"] is None and isinstance(rec.get("val_loss"), (int, float)):
                self.s["first_val"] = float(rec["val_loss"])
            self.s["step"], self.s["tokens_seen"] = st, int(rec.get("tokens_seen", 0) or 0)
            self.s["rate"] = rec.get("tok_per_s")
            self.s["phase"] = "Training"
            if not str(self.s["detail"]).startswith("Switched") and not self.s.get("held_detail"):   # notes stay up
                self.s["detail"] = ("It reads your library and adjusts itself a little after each batch." if self.s.get("library_only")
                                    else "It reads your library and its lessons and adjusts itself a little after each batch.")

    def source(self, library_only: bool, chapters: int, examples: int, switched: bool = False) -> None:
        """What it trains on: the library alone, or everything (and whether that was just switched)."""
        with self._lock:
            self.s.update(library_only=bool(library_only), chapters=int(chapters), examples=int(examples))
            if switched:
                self.s["switches"].append({"step": self.s["step"], "library_only": bool(library_only)})
                self.s["phase"] = "Training"
                self.s["detail"] = ("Switched: from here on it learns from your library alone." if library_only else
                                    "Switched: from here on it learns from its teachers' lessons as well as your library.")

    def notice_line(self, text: str) -> None:
        with self._lock:
            self.s.setdefault("library_notes", []).append(str(text))

    def words(self, res: dict[str, Any]) -> None:
        """A round of word exercises: how many, and the newest, shown as a lesson."""
        with self._lock:
            self.s["word_res"] = {k: res.get(k) for k in ("rows", "words", "message")}
            if res.get("latest"):
                self.s["lessons"] = (self.s["lessons"] + [dict(res["latest"])])[-30:]

    def drill(self, rec: dict[str, Any], done: bool = False) -> None:
        """The right-and-wrong drill as it goes: asked, right, and the newest marked answer."""
        with self._lock:
            self.s["drill"] = {k: rec.get(k) for k in ("asked", "right", "of", "message")}
            if rec.get("latest"):
                r = rec["latest"]
                self.s["lessons"] = (self.s["lessons"] + [{"kind": r["task"], "prompt": r["prompt"], "text": r["feedback"],
                                                            "teacher": "the right-and-wrong drill", "right": r["right"]}])[-30:]
            if not done and rec.get("of"):
                self.s["phase"] = "Right or wrong"
                self.s["detail"] = (f"Question {rec['asked']:,} of {rec['of']:,}: {rec['right']:,} answered right so far, "
                                    "each before it was shown the answer.")
                self.s["teach_done"], self.s["teach_want"] = int(rec["asked"]), int(rec["of"])

    def pair_test(self, rec: dict[str, Any]) -> None:
        """A self-test on the held-out pairs, taken during training."""
        with self._lock:
            self.s.setdefault("pair_tests", []).append({k: rec.get(k) for k in ("step", "score", "asked", "chance", "seconds")})

    def quiz(self, q: dict[str, Any]) -> None:
        with self._lock:
            self.s["quiz_now"] = q

    def notice(self, text: str) -> None:
        """Something the trainer had to change, in a sentence (fitting into memory): shown until the next one."""
        with self._lock:
            self.s.setdefault("notices", []).append(str(text))
            self.s["detail"] = str(text)
            self.s["held_detail"] = True

    def tick(self, step: int, loss: Optional[float] = None) -> None:
        """Every step, between the checks: the count, and that step's loss for the chart."""
        with self._lock:
            if step < self.s["step"]:
                self.s["pass_start"] = step - 1
            self.s["step"] = int(step)
            if loss is not None and math.isfinite(loss):
                curve = self.s["curve"]
                curve.append([int(step), round(float(loss), 4)])
                if len(curve) > 2000:            # keep every other old point: the whole session stays on the chart
                    self.s["curve"] = curve[:1000:2] + curve[1000:]
            if self.s["phase"] != "Training":
                self.s["phase"] = "Training"
                self.s["detail"] = ("It reads your library and adjusts itself a little after each batch." if self.s.get("library_only")
                                    else "It reads your library and its lessons and adjusts itself a little after each batch.")

    def ask_for_sample(self) -> None:
        self._want_sample.set()

    def watcher(self, model: Any, tok: Any, rec: dict[str, Any]) -> None:
        """Handed the model by the trainer after each evaluation: write a sample now and then, or when asked."""
        with self._lock:
            due = (not self.s["samples"]) or time.time() - self.s["last_sample_at"] >= SAMPLE_SECONDS
            opening = self.s["opening"]
        if not (due or self._want_sample.is_set()) or not opening:
            return
        self._want_sample.clear()
        text = sample(model, tok, opening)
        with self._lock:
            self.s["samples"] = (self.s["samples"] + [{"step": int(rec.get("step", 0)), "text": text, "at": time.time()}])[-20:]
            self.s["last_sample_at"] = time.time()
            if self.s["before"] is None and len(self.s["samples"]) == 1:
                self.s["before"] = ""

    def finish(self, result: dict[str, Any]) -> None:
        with self._lock:
            self.s["running"] = False
            self.s["ended"] = time.time()
            self.s["result"] = str(result.get("message", ""))
            self.s["phase"] = "Paused" if result.get("paused") else ("Finished" if result.get("trained") else "Stopped")
            self.s["detail"] = self.s["result"]

    # -- read by the window
    def snapshot(self, learned: Optional[Any] = None) -> dict[str, Any]:
        """Everything the window shows, worked out: the progress bar's fraction, the numbers line, and the
        sentences about what it has learned. `learned` is called (at most every ten seconds) for the lines
        that need the files on disk."""
        with self._lock:
            s = json.loads(json.dumps(self.s, default=str))
        now = (s["ended"] or time.time()) if s["started"] else time.time()
        elapsed = now - s["started"] if s["started"] else 0.0
        frac, left = None, None
        if s["phase"] in ("Being taught", "Right or wrong") and s["teach_want"]:
            frac = s["teach_done"] / max(1, s["teach_want"])
        elif s["minutes"] is not None and s["started"]:
            frac = min(1.0, elapsed / max(1.0, s["minutes"] * 60))
            left = max(0.0, s["minutes"] * 60 - elapsed) if s["running"] else 0.0
        elif s["pass_steps"] and s["first_step"] is not None:     # until paused: how far through the current round of steps
            frac = ((s["step"] - s["first_step"]) % max(1, s["pass_steps"])) / max(1, s["pass_steps"])
        if not s["running"] and s["phase"] == "Finished":
            frac = 1.0
        hist = s["history"]
        last = hist[-1] if hist else {}
        bits = [f"Step {s['step']:,}"]
        if s["first_step"] is not None and s["step"] > s["first_step"]:
            bits[0] += f" ({s['step'] - s['first_step']:,} this session)"
        recent = [c[1] for c in s["curve"][-10:]]
        if recent:
            bits.append(f"loss {sum(recent) / len(recent):.3f}")
        elif last.get("loss") is not None:
            bits.append(f"loss {last['loss']:.3f}")
        if last.get("val") is not None:
            bits.append(f"on unseen text {last['val']:.3f}")
        if s["rate"]:
            bits.append(f"{int(s['rate']):,} tokens a second")
        if s["started"]:
            bits.append(f"{_minutes(elapsed)} so far" + (f", about {_minutes(left)} left" if left else ""))
        numbers = "   ".join(bits)
        if learned is not None and (self._learned_at == 0 or time.time() - self._learned_at > 10 or not s["running"]):
            try:                                 # the lines read from disk: at most every ten seconds while it trains
                self._learned = list(learned())
            except Exception as e:  # a line about the past must never break the window
                self._learned = [f"(Could not read its record: {e})"]
            self._learned_at = time.time()
        samples = s["samples"]
        return {**s, "fraction": frac, "numbers": numbers, "learned": self._lines(s) + list(self._learned), "elapsed": elapsed,
                "now_sample": samples[-1] if samples else None, "first_sample": samples[0] if samples else None,
                "latest": s["lessons"][-1] if s["lessons"] else None}

    def _lines(self, s: dict[str, Any]) -> list[str]:
        lines: list[str] = []
        if s.get("library_only") is not None:
            if s["library_only"]:
                lines.append(f"What it trains on: your library alone ({s['chapters']:,} chapters of the books and writing "
                             "you added). No other model teaches it, and nothing a model wrote is included"
                             + (f"; {s['examples']:,} word and grammar exercises Gauge made from it by rule." if s["examples"] else "."))
            else:
                lines.append(f"What it trains on: {s['chapters']:,} chapters (your library and your stories) and "
                             f"{s['examples']:,} worked examples, most of them written by its teachers.")
        for text in s.get("library_notes") or []:
            lines.append(text)
        tests = s.get("pair_tests") or []
        if tests:
            pts = ", ".join(f"step {t['step']:,}: {t['score']:.0%}" for t in tests[-6:] if t.get("score") is not None)
            lines.append(f"Self-test every {self_every(tests)} steps on {tests[-1]['asked']:,} held-out right-and-wrong pairs, "
                         f"answered before seeing the answers (chance about {tests[-1]['chance']:.0%}): {pts}.")
        if s.get("word_res"):
            lines.append(s["word_res"]["message"])
        if s.get("drill") and s["drill"].get("message"):
            lines.append(s["drill"]["message"])
        for text in dict.fromkeys(s.get("notices") or []):
            lines.append("Memory: " + text)
        for sw in s.get("switches") or []:
            lines.append(f"At step {sw['step']:,} it was switched to "
                         + ("the library alone." if sw["library_only"] else "learning from its teachers as well."))
        hist = [h for h in s["history"] if h.get("val") is not None]
        if hist:
            now, first = choices(hist[-1]["val"]), choices(s["first_val"])
            line = f"On text it has never trained on, it now hesitates between about {now:,.0f} possible next pieces"
            if first and len(hist) > 1:
                better = 1 - now / first if first else 0
                line += f" (at the start of this session: {first:,.0f}; {'better' if better > 0 else 'no better'}" + \
                        (f" by {better:.0%})." if better > 0 else " yet).")
            else:
                line += "."
            lines.append(line + " Fewer is better: it means it has a firmer idea of what comes next.")
        last = next((h for h in reversed(s["history"]) if h.get("loss") is not None and h.get("val") is not None), None)
        if last and float(last["val"]) - float(last["loss"]) > 0.8:
            lines.append(f"It is learning its training text by heart: it is much surer of text it has trained on (loss "
                         f"{float(last['loss']):.2f}) than of text it has not ({float(last['val']):.2f}). That is when a model "
                         "starts copying. More books, or fewer hours on the same ones, help; the copy guard stops it carrying "
                         "on a copied run when it writes.")
        if s["tokens_seen"]:
            lines.append(f"It has read about {int(s['tokens_seen'] * 0.75):,} words in all its training.")
        t = s["taught"]
        if any(t.values()):
            parts = [f"{t['lessons']} practice scene{'' if t['lessons'] == 1 else 's'}" if t["lessons"] else "",
                     f"{t['answers']} worked answer{'' if t['answers'] == 1 else 's'}" if t["answers"] else "",
                     f"{t['tutored']} correction{'' if t['tutored'] == 1 else 's'} of its own attempts" if t["tutored"] else "",
                     f"{t['words']} word{'' if t['words'] == 1 else 's'} explained" if t["words"] else ""]
            line = f"This session {s['teacher'] or 'its teacher'} taught it " + ", ".join(p for p in parts if p) + "."
            if s["marks"]:
                line += f" Its own attempts were marked {sum(s['marks']) / len(s['marks']):.1f} out of 10."
            if s["words"]:
                line += " Words: " + ", ".join(dict.fromkeys(s["words"])) + "."
            lines.append(line)
        return lines


def self_every(tests: list[dict[str, Any]]) -> str:
    steps = [t["step"] for t in tests]
    gaps = {b - a for a, b in zip(steps, steps[1:]) if b > a}
    return f"{min(gaps):,}" if gaps else "100"


def learned_lines(cfg: Any) -> list[str]:
    """What GaugeLM has learned over all its sessions, from the records on disk."""
    from . import NativeTrainer, checkwork, school

    datasets = Path(cfg.models_dir) / "datasets"
    out: list[str] = []
    card = school.report_card(datasets)
    if card["rows"]:
        out.append(card["line"])
    tr = checkwork.trend(datasets)
    if tr["checks"]:
        out.append(tr["line"])
    words = list((school._load(datasets).get("words") or {}).keys())
    if words:
        out.append(f"Words it has been taught ({len(words)}): " + ", ".join(words[-12:]) + ("" if len(words) <= 12 else ", ..."))
    counts = {name: n for name, n in card["counts"].items() if n}
    extra = {"sft.jsonl": "examples you approved", "author_edits.jsonl": "of your edits", "characters.jsonl": "character lessons",
             "seed.jsonl": "starter lessons"}
    for fname, label in extra.items():
        n = school._count(datasets / fname)
        if n:
            counts[label] = n
    if counts:
        say = {"answers": "worked answers", "tutor": "corrections", "lessons": "practice scenes", "words": "word lessons",
               "checks": "corrected passages"}
        listed = ", ".join(f"{n:,} {say.get(k, k)}" for k, n in counts.items())
        if getattr(cfg.native, "library_only", False):
            out.append(f"Worked examples kept on file but left out while it learns from the library alone: {listed}.")
        else:
            out.append(f"Worked examples it trains on: {listed}.")
    from . import pairs as _pairs
    from . import words as _words

    out.append(_words.summary(cfg)["line"])
    out.append(_pairs.summary(cfg)["line"])
    st = NativeTrainer(cfg.native_dir).status()
    if st.get("trained"):
        try:
            info = json.loads((Path(cfg.native_dir) / "model.json").read_text(encoding="utf-8"))
            size = info.get("config", info)
            out.append(f"Its size: {int(size.get('n_layer', 0))} layers, {int(size.get('n_embd', 0))} wide, "
                       f"a vocabulary of {int(size.get('vocab_size', 0)):,} pieces, reading {int(size.get('block_size', 0))} pieces back.")
        except (OSError, ValueError, TypeError):
            pass
    return out
