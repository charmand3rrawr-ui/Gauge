"""Training that runs short of memory fits itself into less, instead of stopping with "Out of memory".

There is no graphics card where the tests run, so running short is simulated: the model's forward pass
raises the same error CuPy raises (same name, same words) whenever it is given more passages than fit."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from gauge.gui import StudioController
from gauge.native import ModelConfig, NativeTrainer, TrainConfig, memfit
from gauge.native.model import GaugeLM
from tests.test_teach import _novel_folder

TEXT = " ".join(f"word{i % 40} and then more" for i in range(4000))
SHAPE = dict(vocab_size=300, block_size=32, n_layer=1, n_head=2, n_embd=32, n_kv_head=1)


class OutOfMemoryError(Exception):
    """Named like CuPy's (cupy.cuda.memory.OutOfMemoryError)."""


def _cupy_words(n=67_108_864):
    return OutOfMemoryError(f"Out of memory allocating {n:,} bytes (allocated so far: 1,787,236,352 bytes, "
                            "limit set to: 1,803,776,163 bytes).")


def _squeeze(monkeypatch, fits: int, calls: list):
    """The forward pass runs out of memory for more than `fits` passages at once."""
    real = GaugeLM.forward

    def forward(self, x, *a, **k):
        if a or "targets" in k:                           # a training or checking pass: one with targets
            calls.append(int(x.shape[0]))
            if x.shape[0] > fits[0] if isinstance(fits, list) else x.shape[0] > fits:
                raise _cupy_words()
        return real(self, x, *a, **k)

    monkeypatch.setattr(GaugeLM, "forward", forward)


def test_the_error_in_the_screenshot_is_recognised():
    assert memfit.is_out_of_memory(_cupy_words())
    assert memfit.is_out_of_memory(MemoryError()) and memfit.is_out_of_memory(RuntimeError("cudaErrorMemoryAllocation: out of memory"))
    assert not memfit.is_out_of_memory(ValueError("corpus too small"))


def test_running_short_makes_it_train_on_fewer_passages_at_a_time_and_learn_the_same(tmp_path, monkeypatch):
    calls: list = []
    _squeeze(monkeypatch, 2, calls)
    notes = []
    tcfg = TrainConfig(steps=3, batch_size=8, accum_steps=2, eval_every=3, checkpoint_every=3)
    res = NativeTrainer(tmp_path / "m").train([("chapter", TEXT)], ModelConfig(**SHAPE), tcfg, notice=notes.append)
    assert res["step"] == 3 and res["batch_size"] == 2 and res["accum_steps"] == 8           # 8 x 2 = 2 x 8 per update
    assert 8 in calls and 4 in calls and max(calls[calls.index(2):]) <= 2                    # halved twice, then fitted
    assert len(notes) == 2 and "2 passages at a time" in notes[-1] and "learns the same" in notes[-1]
    assert res["memory_notes"] == notes
    assert math.isfinite(res["val_loss"])                                                    # the check fitted too
    fit = json.loads((tmp_path / "m" / memfit.FIT_FILE).read_text())
    assert fit["batch"] == 2 and fit["lifted"] is False
    # The next session starts at what fitted, without running short first.
    calls.clear()
    notes.clear()
    tcfg = TrainConfig(steps=2, batch_size=8, accum_steps=2, eval_every=2, checkpoint_every=2)
    res = NativeTrainer(tmp_path / "m").train([("chapter", TEXT)], ModelConfig(**SHAPE), tcfg, resume=True, notice=notes.append)
    assert max(calls) <= 2 and notes == [] and res["batch_size"] == 2 and res["accum_steps"] == 8


def test_what_fitted_is_forgotten_when_the_model_changes_size(tmp_path):
    memfit.remember(tmp_path, 1000, 32, True, 2, True)
    assert memfit.remembered(tmp_path, 1000, 32, True) == {"batch": 2, "lifted": True}
    assert memfit.remembered(tmp_path, 2000, 32, True) == {} and memfit.remembered(tmp_path, 1000, 64, True) == {}
    assert memfit.remembered(tmp_path, 1000, 32, False) == {}


def test_when_one_passage_does_not_fit_its_share_it_is_allowed_more_of_the_card(tmp_path, monkeypatch):
    calls: list = []
    room = [0]                                            # nothing fits until the share is raised
    _squeeze(monkeypatch, room, calls)

    def lift(xp):
        room[0] = 4
        return "it was allowed up to 90% of the card"

    monkeypatch.setattr(memfit, "lift", lift)
    notes = []
    res = NativeTrainer(tmp_path / "m").train([("chapter", TEXT)], ModelConfig(**SHAPE),
                                              TrainConfig(steps=2, batch_size=4, eval_every=2, checkpoint_every=2), notice=notes.append)
    assert res["step"] == 2 and res["batch_size"] == 1 and "90% of the card" in notes[-1]
    assert json.loads((tmp_path / "m" / memfit.FIT_FILE).read_text())["lifted"] is True


def test_when_nothing_fits_it_says_what_to_do_in_plain_words(tmp_path, monkeypatch):
    _squeeze(monkeypatch, 0, [])
    with pytest.raises(memfit.NotEnoughMemory) as e:
        NativeTrainer(tmp_path / "m").train([("chapter", TEXT)], ModelConfig(**SHAPE), TrainConfig(steps=2, batch_size=4))
    said = str(e.value)
    assert "does not fit" in said and "Shrink GaugeLM" in said and "processor" in said and "allocating" not in said


def test_lifting_the_share_on_a_graphics_card():
    pool = SimpleNamespace(limit=1.8e9, get_limit=lambda: pool.limit, set_limit=lambda fraction: setattr(pool, "limit", fraction * 9e9))
    xp = SimpleNamespace(get_default_memory_pool=lambda: pool,
                         cuda=SimpleNamespace(Device=lambda: SimpleNamespace(mem_info=(6e9, 9e9))))
    said = memfit.lift(xp)
    assert pool.limit == pytest.approx(8.1e9) and "1.8 GB" in said and "8.1 GB" in said and "busy is still limited" in said
    assert memfit.lift(xp) is None                        # already lifted
    assert memfit.lift(np) is None


def test_the_studio_session_explains_instead_of_an_error_box(cfg, db, tmp_path, monkeypatch):
    ctl = StudioController(cfg, db)
    ctl.add_material([str(_novel_folder(tmp_path))])
    cfg.native.steps = 2
    _squeeze(monkeypatch, 0, [])
    res = ctl.train_gaugelm(None, teach=False)            # returns: no exception reaches the window
    assert res["trained"] is False and "does not fit" in res["message"] and "saved and safe" in res["message"]
    assert ctl.training_view()["phase"] == "Stopped"


def test_the_studio_shows_what_it_changed_and_frees_the_writers_copy(cfg, db, tmp_path, monkeypatch):
    ctl = StudioController(cfg, db)
    ctl.add_material([str(_novel_folder(tmp_path))])
    cfg.native.steps = 2
    _squeeze(monkeypatch, 4, [])                          # the Studio trains 8 at a time: halved once
    cfg.llm.provider = "native"
    ctl._pipe = object()                                  # the writer holding its own copy of GaugeLM
    seen = []
    monkeypatch.setattr(ctl, "_release_gaugelm", lambda real=ctl._release_gaugelm: (seen.append(ctl._pipe), real()))
    res = ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training(), teach=False)
    assert seen and ctl._pipe is None
    assert res["trained"] and "4 passages at a time" in res["message"]
    v = ctl.training_view()
    assert any(line.startswith("Memory: ") and "4 passages at a time" in line for line in v["learned"])


def test_the_understanding_report_goes_a_few_passages_at_a_time(tmp_path, monkeypatch):
    from gauge.native import understand

    model = GaugeLM(ModelConfig(**SHAPE))
    real = GaugeLM.forward
    sizes = []

    def forward(self, x, *a, **k):
        sizes.append(int(x.shape[0]))
        if x.shape[0] > 3:
            raise _cupy_words()
        return real(self, x, *a, **k)

    monkeypatch.setattr(GaugeLM, "forward", forward)
    rows = np.random.default_rng(0).integers(0, 300, size=(20, 16))
    out = understand._last_log_probs(model, rows)
    assert out.shape == (20, 300) and sizes[0] == 8 and max(sizes[1:]) <= 4 and 2 in sizes
