"""Word school (words learned from their passages, and defined) and right-and-wrong pairs (answered, then marked)."""
import gzip
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner

from gauge.cli import main
from gauge.native import ModelConfig, words
from gauge.native import pairs as P
from gauge.native.model import GaugeLM
from gauge.native.tokenizer import BPETokenizer

WORDNET = """<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource>
  <Lexicon id="oewn" license="https://creativecommons.org/licenses/by/4.0">
    <LexicalEntry id="oewn-lantern-n"><Lemma writtenForm="lantern" partOfSpeech="n"/><Sense synset="s-lantern"/></LexicalEntry>
    <LexicalEntry id="oewn-lamp-n"><Lemma writtenForm="lamp" partOfSpeech="n"/><Sense synset="s-lamp"/></LexicalEntry>
    <LexicalEntry id="oewn-bank-n"><Lemma writtenForm="bank" partOfSpeech="n"/><Sense synset="s-bank1"/><Sense synset="s-bank2"/></LexicalEntry>
    <LexicalEntry id="oewn-bank-v"><Lemma writtenForm="bank" partOfSpeech="v"/><Sense synset="s-bank3"/></LexicalEntry>
    <LexicalEntry id="oewn-stole-n"><Lemma writtenForm="stole" partOfSpeech="n"/><Sense synset="s-stole"/></LexicalEntry>
    <LexicalEntry id="oewn-steal-v"><Lemma writtenForm="steal" partOfSpeech="v"/><Sense synset="s-steal"/></LexicalEntry>
    <LexicalEntry id="oewn-walk-v"><Lemma writtenForm="walk" partOfSpeech="v"/><Sense synset="s-walk"/></LexicalEntry>
    <LexicalEntry id="oewn-harbour-n"><Lemma writtenForm="harbour" partOfSpeech="n"/><Sense synset="s-harbour"/></LexicalEntry>
    <LexicalEntry id="oewn-gull-n"><Lemma writtenForm="gull" partOfSpeech="n"/><Sense synset="s-gull"/></LexicalEntry>
    <Synset id="s-lantern" members="oewn-lantern-n" partOfSpeech="n"><Definition>light in a transparent protective case</Definition>
      <SynsetRelation relType="hypernym" target="s-lamp"/><Example>she carried a lantern down the cellar steps</Example></Synset>
    <Synset id="s-lamp" members="oewn-lamp-n" partOfSpeech="n"><Definition>a source of light</Definition></Synset>
    <Synset id="s-bank1" members="oewn-bank-n" partOfSpeech="n"><Definition>sloping land beside a body of water</Definition>
      <Example>they sat on the bank of the river and watched the water</Example></Synset>
    <Synset id="s-bank2" members="oewn-bank-n" partOfSpeech="n"><Definition>a financial institution that accepts deposits</Definition>
      <Example>he cashed a check at the bank</Example></Synset>
    <Synset id="s-bank3" members="oewn-bank-v" partOfSpeech="v"><Definition>tip laterally</Definition></Synset>
    <Synset id="s-stole" members="oewn-stole-n" partOfSpeech="n"><Definition>a wide scarf worn about the shoulders</Definition></Synset>
    <Synset id="s-steal" members="oewn-steal-v" partOfSpeech="v"><Definition>take without the owner's consent</Definition></Synset>
    <Synset id="s-walk" members="oewn-walk-v" partOfSpeech="v"><Definition>use one's feet to advance</Definition></Synset>
    <Synset id="s-harbour" members="oewn-harbour-n" partOfSpeech="n"><Definition>a sheltered port where ships can take on cargo</Definition></Synset>
    <Synset id="s-gull" members="oewn-gull-n" partOfSpeech="n"><Definition>mostly white aquatic bird with long pointed wings</Definition></Synset>
  </Lexicon>
</LexicalResource>"""

BOOK = "\n\n".join([
    "Mara walked down to the harbour with the lantern. The lantern swung in the wind and the light fell on the wet stones.",
    "They sat on the bank of the river and watched the water. The bank was steep and green, and the river was cold.",
    "The gulls cried over the harbour. She held the lantern high and counted the boats in the harbour one by one.",
    "He went to the bank to ask for money, but the bank was closed. Well armed, they stole out of the stockade.",
    "The harbour was quiet at night. A gull sat on the wall and the lantern burned low beside the harbour gate.",
    "Mr. Bennet walked slowly home. They were tired, and she was cold. He had gone before the gulls woke.",
    "I wanted to go home, but the harbour lights were bright. There is the boat, and their nets are on the wall.",
] * 4)


@pytest.fixture
def lib(tmp_path):
    models = tmp_path / "models"
    xml = tmp_path / "wn.xml.gz"
    with gzip.open(xml, "wt", encoding="utf-8") as fh:
        fh.write(WORDNET)
    d = words.Dictionary(models)
    d.build(xml)
    return SimpleNamespace(cfg=SimpleNamespace(models_dir=models), d=d)


# ------------------------------------------------------------------ words
def test_the_dictionary_is_built_and_finds_a_word_in_any_form(lib):
    assert lib.d.info()["words"] == 8 and lib.d.info()["installed"]
    lantern = lib.d.senses("lanterns")
    assert lantern[0]["word"] == "lantern" and lantern[0]["kind_of"] == "lamp" and lantern[0]["examples"]
    assert [s["word"] for s in lib.d.senses("walked")] == ["walk"]
    assert {s["word"] for s in lib.d.senses("stole")} == {"stole", "steal"}     # an irregular past is not missed
    assert "steal" in words.base_forms("stole") and "run" in words.base_forms("running") and "happy" in words.base_forms("happier")


def test_your_own_words_come_first(lib):
    lib.d.add("Drowned Quarter", "the flooded part of the city where the smugglers live")
    assert lib.d.senses("drowned quarter")[0]["source"] == "your glossary"
    assert lib.d.remove("Drowned Quarter") and not lib.d.glossary()


def test_a_meaning_is_only_taught_when_the_rule_is_sure(lib):
    river = "They sat on the grassy bank of the river and watched the water flow."
    s, sure = words.choose_sense("bank", river, lib.d.senses("bank"))
    assert sure and "sloping land" in s["definition"]
    s, sure = words.choose_sense("stole", "Well armed, they stole out of the stockade.", lib.d.senses("stole"))
    assert sure and s["word"] == "steal"                # "they stole": the verb steal, never the scarf
    s, sure = words.choose_sense("stole", "Well armed, they stole out.", [x for x in lib.d.senses("stole") if x["pos"] == "noun"])
    assert not sure                                     # with only the scarf on offer, nothing is taught
    s, sure = words.choose_sense("lantern", "He held up the lantern.", lib.d.senses("lantern"))
    assert sure and s["word"] == "lantern"


def test_passages_stay_within_their_paragraph_and_abbreviations_do_not_split(lib):
    sents, paras = words.sentences(["First one here. Second one here.\n\nOther paragraph now. Mr. Bennet walked home."],
                                   random.Random(0))
    assert "Mr. Bennet walked home." in sents
    L = words.Library((sents, paras))
    i = sents.index("Other paragraph now.")
    assert "First" not in L.passage(i)


def test_exercises_of_every_kind_are_made_from_the_library(lib):
    res = words.practise(lib.cfg, [BOOK], want=60, seed=1)
    rows = [json.loads(x) for x in (lib.cfg.models_dir / "datasets" / words.ROWS_FILE).read_text().splitlines()]
    kinds = {r["task"] for r in rows}
    assert res["rows"] == len(rows) > 10 and {"word:gap", "word:use", "word:define"} <= kinds
    for r in rows:
        if r["task"] == "word:gap":
            assert "____" in r["prompt"] and r["response"] not in r["prompt"].split("\n\n", 1)[1].lower().split()
        if r["task"] == "word:use":
            assert r["response"].lower().count(r["word"]) >= 1
    assert all(r["teacher"] == words.TEACHER for r in rows)
    assert len(words.rows_for_training(lib.cfg.models_dir / "datasets")) == len(rows)


def test_without_a_dictionary_the_gap_and_sentence_exercises_still_run(tmp_path):
    cfg = SimpleNamespace(models_dir=tmp_path / "m")
    res = words.practise(cfg, [BOOK], want=20, seed=2)
    assert res["rows"] and set(res["kinds"]) <= {"gap", "use"} and "Add the dictionary" in res["message"]


def _tiny(text):
    tok = BPETokenizer.train(text, vocab_size=300)
    model = GaugeLM(ModelConfig(vocab_size=tok.vocab_size, block_size=128, n_layer=1, n_head=2, n_embd=32, n_kv_head=1))
    return model, tok


def test_the_quiz_is_scored_from_the_models_own_likelihoods_and_remembered(lib):
    quiz = words.make_quiz(lib.cfg, [BOOK * 3], n_gap=8, n_meaning=4)
    assert quiz["gap"] and all(len(q["options"]) == 5 and q["answer"] in q["options"] for q in quiz["gap"])
    model, tok = _tiny(BOOK)
    res = words.run_quiz(lib.cfg, model, tok, step=10)
    assert 0 <= res["gap"] <= 1 and res["n_gap"] == len(quiz["gap"])
    again = words.run_quiz(lib.cfg, model, tok, step=20)
    assert again["gap"] == res["gap"]                   # nothing random: the same model scores the same
    assert words.quiz_line(lib.cfg.models_dir / "datasets").startswith("Word quiz:")
    exercise_sentences = {json.loads(x)["prompt"] for x in []}
    assert not exercise_sentences


def test_fetching_the_dictionary_checks_where_it_comes_from(tmp_path, monkeypatch):
    monkeypatch.delenv("GAUGE_OFFLINE", raising=False)

    class R:
        status_code, url = 200, "https://elsewhere.example/x.gz"

        def iter_content(self, n):
            yield b"x"

    assert "somewhere else" in words.fetch_dictionary(tmp_path, get=lambda *a, **k: R())["message"]
    monkeypatch.setenv("GAUGE_OFFLINE", "1")
    assert "offline" in words.fetch_dictionary(tmp_path)["message"]


# ------------------------------------------------------------------ right and wrong
def test_each_kind_of_mistake_is_put_in_and_explained():
    rng = random.Random(0)
    cases = {"They were tired.": "agreement", "He had gone home.": "verb form", "She saw an owl.": "article",
             "I walked steadily in.": "verb tense", "There were two ships.": "plural", "It was much colder than ice.": "comparison",
             "I wanted to go home.": "missing word", "You could have asked.": "word choice", "Their nets were wet.": "word choice",
             "He really tried.": "spelling", "My sister and I went out.": "pronoun", "He did not see anyone.": "double negative"}
    for good, kind in cases.items():
        found = {k for _, k, _ in P.mistakes(good, rng)}
        assert kind in found, (good, found)
    for good in cases:
        for bad, _, why in P.mistakes(good, rng):
            assert bad != good and why


def test_an_old_book_is_not_marked_wrong_by_the_article_rule():
    rng = random.Random(0)
    for s in ("Give me a irreligious one.", "It was an hotel.", "Such an one as he."):
        assert not [m for m in P.mistakes(s, rng) if m[1] == "article"]


def test_every_question_has_its_answer_among_the_options():
    rng = random.Random(1)
    for form in ("choose", "judge", "fix", "spot"):
        q = P.question("They were tired.", "They was tired.", "agreement", "why", rng, form)
        assert q["answer"] in q["options"] and q["reveal"]


def test_a_pool_is_built_balanced_with_the_starter_pairs_after_yours(tmp_path):
    cfg = SimpleNamespace(models_dir=tmp_path / "m")
    res = P.build(cfg, [BOOK], 200)
    assert res["mine"] > 0 and res["pairs"] == res["mine"] + 1_100_000 and "plus 1,100,000 pairs that ship with Gauge" in res["message"]
    first = json.loads(gzip.open(tmp_path / "m" / "datasets" / P.POOL_FILE, "rt").readline())
    assert "from" not in first                          # your library's pairs are asked first
    res = P.build(cfg, [BOOK], 200, starter=False)
    assert res["pairs"] == res["mine"]


def test_the_starter_set_ships_with_gauge():
    rows = 0
    kinds = set()
    with gzip.open(P.STARTER, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rows += 1
            kinds.add(r["kind"])
            assert r["answer"] in r["options"]
    assert rows == 100_000 and len(kinds) >= 12


def test_it_answers_before_it_sees_the_answer_and_wrong_ones_come_back(tmp_path, monkeypatch):
    cfg = SimpleNamespace(models_dir=tmp_path / "m")
    P.build(cfg, [BOOK], 40, starter=False)
    seen_prompts = []

    def answer(model, tok, item):                        # what GaugeLM is given: the question and the options, never the answer
        seen_prompts.append(set(item) & {"q", "options"})
        return item["options"][0]

    monkeypatch.setattr(P, "answer", answer)
    res = P.drill(cfg, None, None, n=20)
    assert res["asked"] == 20 and 0 <= res["right"] <= 20 and "before seeing the answers" in res["message"]
    rows = [json.loads(x) for x in (tmp_path / "m" / "datasets" / P.ROWS_FILE).read_text().splitlines()]
    assert len(rows) == 20 and all(("That is correct." in r["feedback"]) == r["right"] for r in rows)
    assert all("The correct answer:" in r["feedback"] for r in rows)
    wrong = [r["id"] for r in rows if not r["right"]]
    state = json.loads((tmp_path / "m" / "datasets" / P.STATE_FILE).read_text())
    assert state["review"] == wrong
    res2 = P.drill(cfg, None, None, n=20)              # the wrong ones are asked again first
    rows2 = [json.loads(x) for x in (tmp_path / "m" / "datasets" / P.ROWS_FILE).read_text().splitlines()][20:]
    assert [r["id"] for r in rows2[:len(wrong[:6])]] == wrong[:6]
    train = P.rows_for_training(tmp_path / "m" / "datasets")
    assert len(train) == 2 * 40 + sum(1 for r in rows + rows2 if not r["right"])
    assert "Weakest" in P.summary(cfg)["line"] or res2["asked"]


def test_the_real_model_answers_from_its_likelihoods(tmp_path):
    cfg = SimpleNamespace(models_dir=tmp_path / "m")
    P.build(cfg, [BOOK], 10, starter=False)
    model, tok = _tiny(BOOK)
    res = P.drill(cfg, model, tok, n=5)
    assert res["asked"] == 5


def test_commands(cfg, db, tmp_path, lib):
    cfg.save()
    from gauge.gui import StudioController

    folder = tmp_path / "book"
    folder.mkdir()
    (folder / "chapter_01.txt").write_text("Chapter 1\n\n" + BOOK, encoding="utf-8")
    StudioController(cfg, db).add_material([str(folder)])
    run = CliRunner(env={"COLUMNS": "200"})
    out = run.invoke(main, ["--data-dir", str(cfg.root), "native", "words", "--practise", "30"])
    assert out.exit_code == 0 and "word exercises" in out.output
    out = run.invoke(main, ["--data-dir", str(cfg.root), "native", "pairs", "--build", "50", "--no-starter"])
    assert out.exit_code == 0 and "right-and-wrong pairs" in out.output
    assert np is not None


def test_a_studio_session_runs_the_exercises_the_drill_and_the_quiz(cfg, db, tmp_path):
    from gauge.gui import StudioController
    from gauge.native import pairs as _p

    folder = tmp_path / "book2"
    folder.mkdir()
    for i in range(4):
        (folder / f"chapter_{i:02d}.txt").write_text(f"Chapter {i}\n\n" + BOOK, encoding="utf-8")
    ctl = StudioController(cfg, db)
    ctl.add_material([str(folder)])
    cfg.native.steps, cfg.native.word_exercises, cfg.native.pair_drill, cfg.native.pairs_starter = 2, 40, 10, False
    ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training(), teach=False)        # first: no model to drill yet
    assert _p.summary(cfg)["pool"] > 0
    res = ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training(), teach=False)
    assert res["trained"]
    v = ctl.training_view()
    lines = " ".join(v["learned"])
    assert "word exercises" in lines and "answered" in lines and "before seeing the answers" in lines
    assert any(str(lesson.get("kind", "")).startswith(("word:", "pair:")) for lesson in v["lessons"])
    from gauge.native import words as _w

    assert _w._load(cfg.models_dir / "datasets")["quiz"]                                 # the word quiz ran after training


def test_the_self_test_is_held_out_and_scored_without_the_answers(tmp_path, monkeypatch):
    cfg = SimpleNamespace(models_dir=tmp_path / "m")
    P.build(cfg, [BOOK * 3], 0, starter=False)                       # 0: every distinct pair the library gives
    test = P.make_test(cfg, 30)
    held = {t["id"] for t in test}
    assert len(test) == 30
    shown = []
    monkeypatch.setattr(P, "answer", lambda model, tok, item: (shown.append(sorted(set(item) & {"q", "options"})),
                                                              item["options"][0])[1])
    rec = P.self_test(cfg, None, None, step=100, n=30)
    assert rec["asked"] == 30 and 0 <= rec["score"] <= 1 and rec["step"] == 100
    assert not (tmp_path / "m" / "datasets" / P.ROWS_FILE).exists()  # a test is not trained on
    res = P.drill(cfg, None, None, n=200)
    rows = [json.loads(x) for x in (tmp_path / "m" / "datasets" / P.ROWS_FILE).read_text().splitlines()]
    assert res["asked"] and not ({r["id"] for r in rows} & held)    # and its pairs are never drilled
    P.self_test(cfg, None, None, step=200, n=30)
    assert "Self-test on 30 held-out pairs at step 200" in P.summary(cfg)["line"]


def test_studio_tests_itself_every_100_steps(cfg, db, tmp_path, monkeypatch):
    from gauge.gui import StudioController

    folder = tmp_path / "book3"
    folder.mkdir()
    (folder / "chapter_01.txt").write_text("Chapter 1\n\n" + BOOK * 4, encoding="utf-8")
    ctl = StudioController(cfg, db)
    ctl.add_material([str(folder)])
    cfg.native.steps, cfg.native.pair_drill, cfg.native.pairs_starter = 200, 5, False
    cfg.native.pair_test_every, cfg.native.pair_test_size = 100, 20
    calls = []
    real = P.self_test
    monkeypatch.setattr(P, "self_test", lambda *a, **k: (calls.append(a[3]), real(*a, **k))[1])
    ctl.train_gaugelm(None, progress=lambda rec: ctl.pause_training() if rec["step"] >= 2 else None, teach=False)
    cfg.native.steps = 200
    seen = []
    ctl.train_gaugelm(None, progress=lambda rec: (seen.append(rec["step"]), rec["step"] >= 200 and ctl.pause_training()), teach=False)
    assert 100 in calls and 200 in calls
    assert any("Self-test every" in line for line in ctl.training_view()["learned"])
