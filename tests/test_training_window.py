"""The GaugeLM training window: progress, the step, the loss, what it writes as it learns, and what it learned."""
import math
import sys
import time
from types import SimpleNamespace

from gauge.gui import StudioController
from gauge.native import watch
from gauge.native.watch import TrainingView
from tests.test_teach import _novel_folder


class _Tok:
    def encode(self, text):
        return [ord(c) % 50 for c in text]

    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)


class _Model:
    cfg = SimpleNamespace(block_size=256)

    def __init__(self):
        self.asked = 0

    def generate(self, ids, max_new_tokens, **kw):
        self.asked += 1
        assert kw["temperature"] == 0.7 and kw["rng"] is not None          # the same seed each time, so only learning changes it
        return list(ids) + [self.asked] * 5


def test_the_opening_line_comes_from_the_library_and_stays_put():
    texts = ["# Heading\nshort line\n" + "Mara walked along the harbour wall counting the boats while the gulls cried " * 3]
    assert watch.opening_line(texts) == "Mara walked along the harbour wall counting the boats while the gulls cried Mara"
    assert watch.opening_line([]).startswith("The door at the end")
    assert math.isclose(watch.choices(math.log(40)), 40) and watch.choices(None) is None and watch.choices(float("nan")) is None


def test_the_view_follows_a_session_from_lessons_to_training():
    v = TrainingView()
    v.begin(minutes=30, pass_steps=200, step=1000, opening="Mara walked")
    snap = v.snapshot()
    assert snap["running"] and snap["phase"] == "Getting ready" and snap["first_step"] == 1000
    v.lesson({"teacher": "qwen2.5:7b", "done": 2, "want": 8, "answers": 1, "tutored": 1, "lessons": 0, "words": 0,
              "latest": {"kind": "summary", "prompt": "Summarise this", "text": "She ran.", "mark": 4.0, "teacher": "qwen2.5:7b",
                         "student": "she she ran"}})
    v.lesson({"teacher": "qwen2.5:7b", "done": 3, "want": 8, "answers": 1, "tutored": 1, "lessons": 0, "words": 1,
              "latest": {"kind": "word", "word": "lantern", "text": "A lamp you carry.", "teacher": "qwen2.5:7b"}})
    snap = v.snapshot()
    assert snap["phase"] == "Being taught" and "lesson 3 of 8" in snap["detail"] and snap["fraction"] == 3 / 8
    assert len(snap["lessons"]) == 2 and snap["latest"]["word"] == "lantern"
    taught = next(line for line in snap["learned"] if line.startswith("This session"))
    assert "1 worked answer" in taught and "1 correction" in taught and "marked 4.0 out of 10" in taught and "lantern" in taught
    v.tick(1003, 4.5)
    assert v.snapshot()["phase"] == "Training" and v.snapshot()["step"] == 1003 and v.snapshot()["curve"] == [[1003, 4.5]]
    for i in range(4, 50):
        v.tick(1000 + i, 3.5)
    v.step({"step": 1025, "loss": 4.0, "val_loss": math.log(400), "tokens_seen": 40_000, "tok_per_s": 900})
    v.step({"step": 1050, "loss": 3.5, "val_loss": math.log(100), "tokens_seen": 80_000, "tok_per_s": 950})
    snap = v.snapshot()
    assert "Step 1,050 (50 this session)" in snap["numbers"] and "loss 3.500" in snap["numbers"] and "950 tokens a second" in snap["numbers"]
    assert "left" in snap["numbers"] and 0 <= snap["fraction"] < 0.1          # 30 minutes asked for; seconds have passed
    unsure = snap["learned"][0]
    assert "about 100 possible next pieces" in unsure and "at the start of this session: 400" in unsure and "better by 75%" in unsure
    assert any("about 60,000 words" in line for line in snap["learned"])
    v.finish({"trained": True, "paused": True, "message": "Training paused after 1 minute."})
    snap = v.snapshot()
    assert not snap["running"] and snap["phase"] == "Paused" and snap["detail"] == "Training paused after 1 minute."


def test_until_paused_the_bar_shows_the_round_of_steps():
    v = TrainingView()
    v.begin(minutes=None, pass_steps=200, step=1000, opening="x")
    v.tick(1050)
    assert v.snapshot()["fraction"] == 0.25
    v.tick(1250)                                          # into the second round
    assert v.snapshot()["fraction"] == 0.25


def test_samples_are_written_every_few_minutes_and_when_asked(monkeypatch):
    v = TrainingView()
    v.begin(minutes=None, pass_steps=200, step=0, opening="Mara walked")
    model, tok = _Model(), _Tok()
    v.watcher(model, tok, {"step": 25})
    v.watcher(model, tok, {"step": 50})                   # too soon after the first
    assert model.asked == 1 and v.snapshot()["now_sample"]["step"] == 25
    v.ask_for_sample()
    v.watcher(model, tok, {"step": 75})
    assert model.asked == 2 and v.snapshot()["now_sample"]["step"] == 75 and v.snapshot()["first_sample"]["step"] == 25
    monkeypatch.setattr(watch, "SAMPLE_SECONDS", 0.0)
    v.watcher(model, tok, {"step": 100})
    assert model.asked == 3
    v2 = TrainingView()
    v2.begin(None, 200, 0, "")                           # no opening yet: nothing is asked of the model
    v2.watcher(model, tok, {"step": 1})
    assert model.asked == 3


def test_a_failing_watcher_never_stops_training(cfg, db, tmp_path):
    from gauge.native import ModelConfig, NativeTrainer, TrainConfig

    text = " ".join(f"word{i % 40}" for i in range(6000))
    calls = []

    def watcher(model, tok, rec):
        calls.append(rec["step"])
        raise RuntimeError("drawing failed")

    ticks = []
    tr = NativeTrainer(tmp_path / "m")
    res = tr.train([("chapter", text)], ModelConfig(vocab_size=300, block_size=32, n_layer=1, n_head=2, n_embd=32, n_kv_head=1),
                   TrainConfig(steps=4, batch_size=2, eval_every=2, checkpoint_every=4), watch=watcher,
                   tick=lambda step, loss: ticks.append((step, loss)))
    assert res["step"] == 4 and calls == [2, 4] and [t[0] for t in ticks] == [1, 2, 3, 4] and all(t[1] > 0 for t in ticks)


def test_a_real_session_fills_the_window(cfg, db, tmp_path, monkeypatch):
    """GaugeLM trained for real (two tiny rounds), taught by the stand-in model: every part of the window has something."""
    monkeypatch.setattr(watch, "SAMPLE_SECONDS", 0.0)
    cfg.native.steps = 2
    ctl = StudioController(cfg, db)
    ctl.add_material([str(_novel_folder(tmp_path))])
    res = ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training())       # pause at its first check
    assert res["trained"] and res["paused"]
    v = ctl.training_view()
    assert v["phase"] == "Paused" and not v["running"] and v["history"] and v["samples"] and v["latest"]
    assert v["opening"] and v["before"] in ("", None)    # first ever session: nothing to compare with
    assert any("hesitates between" in line for line in v["learned"]) and any(line.startswith("Its size:") for line in v["learned"])
    assert any(line.startswith("Worked examples it trains on") for line in v["learned"])
    res = ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training())       # a second session has a 'before'
    v = ctl.training_view()
    assert v["before"] and v["first_step"] == 2 and v["step"] > 2
    got = ctl.sample_now()                                # not training: written now from the saved model
    assert "wrote a sample" in got["message"] and ctl.training_view()["now_sample"]["text"] == got["text"]


def test_nothing_to_train_on_is_shown_as_stopped(cfg, db):
    ctl = StudioController(cfg, db)
    res = ctl.train_gaugelm(1)
    assert not res["trained"]
    v = ctl.training_view()
    assert v["phase"] == "Stopped" and "nothing to train on" in v["detail"]
    assert "not been trained" in ctl.sample_now()["message"]


def test_the_training_window_opens_with_training_and_from_the_menu(cfg, db, tmp_path, monkeypatch):
    """The real window code, driven with the stand-in toolkit: it proves the handlers are wired, not how it looks."""
    from gauge import gui
    from tests.test_teach import _fake_tkinter, _wait_for_jobs, _Widget

    mods, shown = _fake_tkinter(_novel_folder(tmp_path))
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    later = []

    def after(self, ms, fn):                              # the once-a-second refresh is kept for the test to run by hand
        later.append(fn) if ms >= 500 else fn()

    monkeypatch.setattr(_Widget, "after", after)
    _Widget.buttons, _Widget.listboxes, _Widget.menu = {}, [], {}
    cfg.native.steps = 2
    gui.run_studio(cfg, db)
    _wait_for_jobs()
    _Widget.buttons["Teach Gauge"]()
    _Widget.buttons["Add a folder..."]()
    _wait_for_jobs()
    assert "Show training progress..." in _Widget.menu
    _Widget.menu["Show training progress..."]()           # before any training: it opens and says so
    assert {"Pause training", "Write a sample now", "Close this window"} <= set(_Widget.buttons)
    assert later
    real_train = StudioController.train_gaugelm
    monkeypatch.setattr(StudioController, "train_gaugelm",
                        lambda self, minutes=None, progress=None, teach=True: real_train(self, None, lambda r: self.pause_training(), teach))
    _Widget.buttons["Close this window"]()
    _Widget.menu["Start training GaugeLM"]()              # starting training opens the window
    _wait_for_jobs()
    for fn in list(later)[-3:]:
        fn()                                              # a refresh after the session: it draws the finished state
    _Widget.buttons["Write a sample now"]()
    _wait_for_jobs()
    assert not [s for s in shown if s[0] == "error"], shown
    time.sleep(0)
