"""The switch on the training window: let other models teach GaugeLM, or have it learn from the library alone."""
import json
import sys

from gauge.gui import StudioController
from gauge.native import NativeTrainer, gather_texts, school
from gauge.settings import SWITCHES
from tests.test_teach import _novel_folder


def _story(cfg):
    """A story with a chapter written for it (by a model), and a lesson a teacher wrote."""
    d = cfg.projects_dir / "the-story" / "chapters"
    d.mkdir(parents=True)
    (cfg.projects_dir / "the-story" / "project.json").write_text(json.dumps({"name": "The Story", "written": 1}), encoding="utf-8")
    (d / "chapter_001.md").write_text("# Chapter 1\n\nMODEL-WRITTEN CHAPTER " + "words " * 200, encoding="utf-8")
    ds = cfg.models_dir / "datasets"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "lessons.jsonl").write_text(json.dumps({"task": "lesson", "prompt": "Write a scene.", "response": "TEACHER LESSON",
                                                  "teacher": "qwen2.5:7b"}) + "\n", encoding="utf-8")


def _texts(docs):
    return " ".join(t + " " + k for k, t in docs)


def test_the_shared_builder_leaves_out_everything_a_model_wrote(cfg, db, tmp_path):
    StudioController(cfg, db).add_material([str(_novel_folder(tmp_path))])
    _story(cfg)
    everything = _texts(gather_texts(db, cfg.projects_dir, cfg.models_dir / "datasets"))
    assert "MODEL-WRITTEN CHAPTER" in everything and "TEACHER LESSON" in everything
    alone = gather_texts(db, cfg.projects_dir, cfg.models_dir / "datasets", library_only=True)
    assert alone and all(k == "prose" for k, _ in alone)
    assert "MODEL-WRITTEN CHAPTER" not in _texts(alone) and "TEACHER LESSON" not in _texts(alone)


def test_the_switch_is_saved_and_says_what_it_means(cfg, db):
    ctl = StudioController(cfg, db)
    assert ctl.library_only()["library_only"] is False
    res = ctl.library_only(True)
    assert res["library_only"] and cfg.native.library_only and "library alone" in res["message"]
    assert "no chapters written for your stories" in res["message"]
    from gauge.config import GaugeConfig

    assert GaugeConfig.load(cfg.data_dir).native.library_only
    assert "teach GaugeLM again" in ctl.library_only(False)["message"]
    assert "native.library_only" in {s.key for s in SWITCHES}


def test_library_alone_means_no_teacher_is_asked_and_nothing_a_model_wrote_is_trained_on(cfg, db, tmp_path, monkeypatch):
    ctl = StudioController(cfg, db)
    ctl.add_material([str(_novel_folder(tmp_path))])
    _story(cfg)
    ctl.library_only(True)
    cfg.native.word_exercises = 50
    monkeypatch.setattr(school, "session", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a teacher was asked")))
    seen = []
    real = NativeTrainer.train
    monkeypatch.setattr(NativeTrainer, "train", lambda self, docs, *a, **k: (seen.append(list(docs)), real(self, docs, *a, **k))[1])
    cfg.native.steps = 2
    res = ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training())
    assert res["trained"] and res["lessons"] == 0
    # Only the library's books, and exercises Gauge made from them by rule (no model): nothing a model wrote.
    from gauge.native.train import library_rows

    made = set(library_rows(cfg.models_dir / "datasets"))
    assert seen and all(k == "prose" or (k, t) in made for k, t in seen[0])
    assert "MODEL-WRITTEN CHAPTER" not in _texts(seen[0]) and "TEACHER LESSON" not in _texts(seen[0])
    v = ctl.training_view()
    assert v["library_only"] is True and 0 < v["examples"] <= len(made)
    assert v["learned"][0].startswith("What it trains on: your library alone")
    assert any(line.startswith("Worked examples kept on file but left out") for line in v["learned"])
    assert not any(line.startswith("Worked examples it trains on") for line in v["learned"])


def test_switching_during_training_carries_on_from_the_same_step_with_the_new_text(cfg, db, tmp_path, monkeypatch):
    ctl = StudioController(cfg, db)
    ctl.add_material([str(_novel_folder(tmp_path))])
    _story(cfg)
    seen = []
    real = NativeTrainer.train
    monkeypatch.setattr(NativeTrainer, "train", lambda self, docs, *a, **k: (seen.append(list(docs)), real(self, docs, *a, **k))[1])
    cfg.native.steps = 4
    checks = []

    def progress(rec):                                    # switch at its first check, pause at its second
        checks.append(rec["step"])
        if len(checks) == 1:
            ctl.library_only(True)
        else:
            ctl.pause_training()

    res = ctl.train_gaugelm(None, progress=progress, teach=False)
    assert res["trained"] and len(seen) == 2
    assert "TEACHER LESSON" in _texts(seen[0]) and "MODEL-WRITTEN CHAPTER" in _texts(seen[0])
    assert "TEACHER LESSON" not in _texts(seen[1]) and "MODEL-WRITTEN CHAPTER" not in _texts(seen[1])
    assert checks[1] > checks[0]                           # it carried on from the step it reached, not from the start
    v = ctl.training_view()
    assert v["switches"] == [{"step": checks[0], "library_only": True}]
    assert any(f"At step {checks[0]:,} it was switched to the library alone" in line for line in v["learned"])


def test_switching_during_the_lessons_stops_them(cfg, db, tmp_path, monkeypatch):
    ctl = StudioController(cfg, db)
    ctl.add_material([str(_novel_folder(tmp_path))])
    asked = []

    class Teacher:
        def available(self):
            return True

        def generate(self, prompt, **kw):
            asked.append(kw.get("purpose"))
            ctl.library_only(True)                        # switched off while the first lesson is being written
            return "A short scene about a courier on a night train, who is followed and does not look back. " * 2

    monkeypatch.setattr(school, "teachers", lambda cfg, check=True: [school.Teacher("qwen2.5:7b", Teacher(), "Apache-2.0", True)])
    cfg.native.steps = 2
    res = ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training())
    assert len(asked) == 1 and res["trained"]            # one lesson, then no more were asked for
    assert ctl.training_view()["library_only"] is True


def test_the_training_window_has_the_switch(cfg, db, tmp_path, monkeypatch):
    """The real window code, driven with the stand-in toolkit: it proves the switch is wired, not how it looks."""
    from gauge import gui
    from tests.test_teach import _Check, _fake_tkinter, _Widget

    mods, shown = _fake_tkinter(tmp_path)
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(_Widget, "after", lambda self, ms, fn: None if ms >= 500 else fn())
    _Widget.buttons, _Widget.listboxes, _Widget.menu = {}, [], {}
    gui.run_studio(cfg, db)
    _Widget.menu["Show training progress..."]()
    switch = next(c for c in _Check.made if c.kw.get("text") == "Other models teach it")
    assert switch.kw["variable"].get() is True            # on, as the setting is
    switch.kw["variable"].set(False)                      # what a click does to it
    switch.kw["command"]()
    assert cfg.native.library_only is True
    switch.kw["variable"].set(True)
    switch.kw["command"]()
    assert cfg.native.library_only is False
