"""The copy guard: GaugeLM may use its library's words but not carry on a run copied from it."""
import numpy as np

from gauge.native import ModelConfig, NativeTrainer, TrainConfig
from gauge.native.copyguard import CopyGuard, _hashes, describe
from gauge.native.model import GaugeLM
from gauge.native.watch import TrainingView

rng = np.random.default_rng(0)
TRAINED = rng.integers(0, 300, size=50_000)


def test_every_run_it_was_built_from_is_found_and_new_runs_rarely_are():
    g = CopyGuard.build(TRAINED, n=8)
    assert g.seen(_hashes(TRAINED, 8)).all()                          # never a false "no"
    other = rng.integers(0, 300, size=50_000)
    assert g.seen(_hashes(other, 8)).mean() < 0.01                   # rarely a false "yes"
    assert g.copied_share(list(TRAINED[1000:1400])) == 1.0
    assert g.copied_share(list(other[:400])) < 0.02


def test_while_writing_only_the_next_piece_of_a_copied_run_is_blocked():
    g = CopyGuard.build(TRAINED, n=8)
    recent = list(TRAINED[500:507])                                  # seven pieces of the training text
    nxt = int(TRAINED[507])
    cands = np.array([nxt, (nxt + 1) % 300, (nxt + 2) % 300])
    blocked = g.blocked(recent, cands)
    assert blocked[0] and not blocked[1:].any()
    assert not g.blocked(recent[:3], cands).any()                    # a short shared phrase is never blocked


def test_a_model_that_has_learned_a_text_by_heart_cannot_replay_it(tmp_path):
    text = list(np.random.default_rng(1).permutation(300)[:280])      # every piece once: the parrot never loses its place
    model = GaugeLM(ModelConfig(vocab_size=300, block_size=64, n_layer=1, n_head=2, n_embd=32, n_kv_head=1))
    g = CopyGuard.build(np.array(text), n=8)

    def parrot(x, *a, **k):                                          # a model that has memorised: it always gives the next piece
        seq = list(np.asarray(x)[0])
        logits = np.full((1, len(seq), 300), -5.0)
        for i in range(len(seq)):
            for j in range(len(text) - 1):
                if text[j] == seq[i]:
                    logits[0, i, text[j + 1]] = 10.0
                    break
        return logits, None, None

    model.forward = parrot
    start = text[50:58]
    free = model.generate(start, 40, temperature=0.01, no_repeat_ngram=0, repetition_penalty=1.0)
    guarded = model.generate(start, 40, temperature=0.01, no_repeat_ngram=0, repetition_penalty=1.0, guard=g)
    assert g.copied_share(free[8:]) > 0.9 and g.copied_share(guarded[8:]) < 0.2


def test_training_leaves_a_guard_beside_the_model(tmp_path):
    words = " ".join(f"word{i % 50} and then" for i in range(3000))
    NativeTrainer(tmp_path).train([("prose", words)], ModelConfig(vocab_size=300, block_size=32, n_layer=1, n_head=2, n_embd=32,
                                                                   n_kv_head=1), TrainConfig(steps=2, batch_size=2))
    assert CopyGuard.load(tmp_path) is not None
    assert "its own writing" in describe(0.02) and "largely copied" in describe(0.6)


def test_the_window_warns_when_it_starts_to_memorise():
    v = TrainingView()
    v.begin(None, 100, 0, "x")
    v.step({"step": 25, "loss": 1.2, "val_loss": 3.4})
    assert any("learning its training text by heart" in line for line in v.snapshot()["learned"])
