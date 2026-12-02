"""Right and wrong: sentence pairs for grammar and word choice, answered first, then marked.

Each pair is a real sentence from your library (right) and the same sentence with one mistake put in
(wrong), made by rules, not by a model:

* grammar: "they was", "she have", "a apple", "had went", "two ship", "more bigger", "ran quick",
  "didn't have no";
* word choice: words that are easily mixed up (their / there, its / it's, then / than, lose / loose,
  affect / effect ...) and words that sound alike (peace / piece, weather / whether ...).

Every pair comes with a question, one of four kinds: which sentence is right; is this sentence right;
correct this sentence; which word is wrong. GaugeLM **answers before it sees the answer**: its answer is
the option it finds most likely, worked out from its own predictions with nothing generated and nothing
shown to it. Only then is the correct answer revealed and its answer marked right or wrong. What it trains
on is the question, its own answer, the mark, and the correct answer with the reason, so it learns from
being told it was wrong as well as from the right sentence. Questions it got wrong come back in later
sessions until it gets them right.

A library sentence is assumed to be right as written. Old books have their own spelling and grammar, so a
few "right" sentences will look odd; the mistakes put in are ones no book makes on purpose.
"""
from __future__ import annotations

import gzip
import json
import random
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .words import IRREGULAR, sentences

POOL_FILE = "pairs.jsonl.gz"
ROWS_FILE = "pairs_drilled.jsonl"
STATE_FILE = "pairs_state.json"
MAX_ROWS = 30_000
TEACHER = "Gauge (from your library)"

# ---------------------------------------------------------------------------------- the mistakes
AGREE = [  # (right, wrong, why)
    (r"\b(he|she|it) was\b", lambda m: f"{m.group(1)} were", "After he, she or it the verb is 'was', not 'were'."),
    (r"\b(they|we|you) were\b", lambda m: f"{m.group(1)} was", "After they, we or you the verb is 'were', not 'was'."),
    (r"\b(he|she|it) has\b", lambda m: f"{m.group(1)} have", "After he, she or it the verb is 'has', not 'have'."),
    (r"\b(they|we|I|you) have\b", lambda m: f"{m.group(1)} has", "After I, you, we or they the verb is 'have', not 'has'."),
    (r"\b(he|she|it) does\b", lambda m: f"{m.group(1)} do", "After he, she or it the verb is 'does', not 'do'."),
    (r"\b(they|we|I|you) do\b", lambda m: f"{m.group(1)} does", "After I, you, we or they the verb is 'do', not 'does'."),
    (r"\b(he|she|it) is\b", lambda m: f"{m.group(1)} are", "After he, she or it the verb is 'is', not 'are'."),
    (r"\b(they|we|you) are\b", lambda m: f"{m.group(1)} is", "After they, we or you the verb is 'are', not 'is'."),
    (r"\bI am\b", lambda m: "I is", "After 'I' the verb is 'am'."),
]
PARTICIPLES = {}
for _verb, _forms in {"go": ("went", "gone"), "see": ("saw", "seen"), "take": ("took", "taken"), "give": ("gave", "given"),
                      "write": ("wrote", "written"), "speak": ("spoke", "spoken"), "break": ("broke", "broken"),
                      "choose": ("chose", "chosen"), "drive": ("drove", "driven"), "eat": ("ate", "eaten"),
                      "fall": ("fell", "fallen"), "forget": ("forgot", "forgotten"), "know": ("knew", "known"),
                      "ride": ("rode", "ridden"), "rise": ("rose", "risen"), "begin": ("began", "begun"),
                      "drink": ("drank", "drunk"), "sing": ("sang", "sung"), "swim": ("swam", "swum"), "do": ("did", "done"),
                      "come": ("came", "come"), "run": ("ran", "run"), "throw": ("threw", "thrown"), "grow": ("grew", "grown"),
                      "fly": ("flew", "flown"), "steal": ("stole", "stolen"), "wear": ("wore", "worn"), "tear": ("tore", "torn"),
                      "hide": ("hid", "hidden"), "bite": ("bit", "bitten"), "shake": ("shook", "shaken")}.items():
    PARTICIPLES[_forms[1]] = (_verb, _forms[0])
CONFUSED = [  # word pairs that are easily mixed up: (word, the one it is mistaken for, why)
    ("their", "there", "'their' means belonging to them; 'there' is a place."),
    ("there", "their", "'there' is a place or 'there is'; 'their' means belonging to them."),
    ("its", "it's", "'its' means belonging to it; 'it's' means 'it is'."),
    ("then", "than", "'then' is about time; 'than' compares."),
    ("than", "then", "'than' compares; 'then' is about time."),
    ("lose", "loose", "'lose' is to stop having; 'loose' means not tight."),
    ("loose", "lose", "'loose' means not tight; 'lose' is to stop having."),
    ("affect", "effect", "'affect' is the verb; 'effect' is usually the noun."),
    ("effect", "affect", "'effect' is the noun; 'affect' is the verb."),
    ("accept", "except", "'accept' is to take; 'except' means apart from."),
    ("except", "accept", "'except' means apart from; 'accept' is to take."),
    ("quiet", "quite", "'quiet' means not loud; 'quite' means fairly or completely."),
    ("quite", "quiet", "'quite' means fairly or completely; 'quiet' means not loud."),
    ("whose", "who's", "'whose' means belonging to whom; 'who's' means 'who is'."),
    ("your", "you're", "'your' means belonging to you; 'you're' means 'you are'."),
    ("to", "too", "'to' is the little word before a verb or a place; 'too' means also or more than enough."),
    ("too", "to", "'too' means also or more than enough; 'to' goes before a verb or a place."),
    ("advice", "advise", "'advice' is the noun; 'advise' is the verb."),
    ("breath", "breathe", "'breath' is the noun; 'breathe' is the verb."),
    ("breathe", "breath", "'breathe' is the verb; 'breath' is the noun."),
    ("led", "lead", "the past of 'to lead' is 'led'."),
    ("past", "passed", "'past' is a time or a place beyond; 'passed' is the verb."),
    ("passed", "past", "'passed' is the verb; 'past' is a time or a place beyond."),
    ("principal", "principle", "'principal' means main or a head; 'principle' is a rule or belief."),
    ("principle", "principal", "'principle' is a rule or belief; 'principal' means main."),
    ("desert", "dessert", "a 'desert' is dry land; 'dessert' is a sweet course."),
    ("weather", "whether", "'weather' is rain and sun; 'whether' introduces a choice."),
    ("whether", "weather", "'whether' introduces a choice; 'weather' is rain and sun."),
    ("aloud", "allowed", "'aloud' means out loud; 'allowed' means permitted."),
    ("allowed", "aloud", "'allowed' means permitted; 'aloud' means out loud."),
    ("bare", "bear", "'bare' means uncovered; a 'bear' is an animal, and to 'bear' is to carry."),
    ("break", "brake", "to 'break' is to smash; a 'brake' stops a wheel."),
    ("peace", "piece", "'peace' is calm or no war; a 'piece' is a part."),
    ("piece", "peace", "a 'piece' is a part; 'peace' is calm or no war."),
    ("plain", "plane", "'plain' means simple, or flat land; a 'plane' flies."),
    ("right", "write", "'right' is correct or a side; to 'write' is to put words down."),
    ("write", "right", "to 'write' is to put words down; 'right' is correct or a side."),
    ("threw", "through", "'threw' is the past of throw; 'through' means from one side to the other."),
    ("through", "threw", "'through' means from one side to the other; 'threw' is the past of throw."),
    ("weight", "wait", "'weight' is heaviness; to 'wait' is to stay."),
    ("wait", "weight", "to 'wait' is to stay; 'weight' is heaviness."),
    ("weak", "week", "'weak' means not strong; a 'week' is seven days."),
    ("week", "weak", "a 'week' is seven days; 'weak' means not strong."),
    ("whole", "hole", "'whole' means all of it; a 'hole' is a gap."),
    ("hole", "whole", "a 'hole' is a gap; 'whole' means all of it."),
    ("here", "hear", "'here' is this place; to 'hear' is to listen."),
    ("hear", "here", "to 'hear' is to listen; 'here' is this place."),
    ("knew", "new", "'knew' is the past of know; 'new' means not old."),
    ("new", "knew", "'new' means not old; 'knew' is the past of know."),
    ("know", "no", "to 'know' is to be sure of; 'no' is the opposite of yes."),
    ("would", "wood", "'would' is a helping verb; 'wood' is what trees are made of."),
    ("wood", "would", "'wood' is what trees are made of; 'would' is a helping verb."),
    ("tale", "tail", "a 'tale' is a story; a 'tail' is at an animal's back end."),
    ("tail", "tale", "a 'tail' is at an animal's back end; a 'tale' is a story."),
    ("soul", "sole", "a 'soul' is a person's spirit; 'sole' means only, or the bottom of a foot."),
    ("flower", "flour", "a 'flower' grows; 'flour' is ground grain."),
    ("heard", "herd", "'heard' is the past of hear; a 'herd' is a group of animals."),
    ("sight", "site", "'sight' is seeing; a 'site' is a place."),
    ("rain", "reign", "'rain' falls; to 'reign' is to rule."),
    ("reign", "rain", "to 'reign' is to rule; 'rain' falls."),
    ("role", "roll", "a 'role' is a part played; to 'roll' is to turn over."),
    ("son", "sun", "a 'son' is a child; the 'sun' is in the sky."),
    ("sun", "son", "the 'sun' is in the sky; a 'son' is a child."),
    ("meet", "meat", "to 'meet' is to come together; 'meat' is food."),
    ("meat", "meet", "'meat' is food; to 'meet' is to come together."),
    ("steel", "steal", "'steel' is a metal; to 'steal' is to take what is not yours."),
    ("steal", "steel", "to 'steal' is to take what is not yours; 'steel' is a metal."),
    ("course", "coarse", "a 'course' is a path or a part of a meal; 'coarse' means rough."),
    ("coarse", "course", "'coarse' means rough; a 'course' is a path."),
    ("council", "counsel", "a 'council' is a group that decides; 'counsel' is advice."),
    ("stationary", "stationery", "'stationary' means not moving; 'stationery' is paper and pens."),
    ("complement", "compliment", "a 'complement' completes; a 'compliment' praises."),
    ("compliment", "complement", "a 'compliment' praises; a 'complement' completes."),
]
NUMBERS = "two three four five six seven eight nine ten twelve twenty several many few".split()
MISSPELT = {"receive": "recieve", "believe": "beleive", "separate": "seperate", "necessary": "neccessary",
            "occasion": "occassion", "beginning": "begining", "friend": "freind", "weird": "wierd",
            "truly": "truely", "tomorrow": "tommorow", "which": "wich", "really": "realy", "beautiful": "beautifull",
            "especially": "especialy", "immediately": "immediatly", "surprise": "suprise", "government": "goverment",
            "achieve": "acheive", "field": "feild", "chief": "cheif", "ceiling": "cieling", "knowledge": "knowlege",
            "already": "allready", "argument": "arguement", "business": "buisness",
            "certainly": "certainley", "different": "diffrent", "embarrass": "embarass", "finally": "finaly",
            "foreign": "foriegn", "forty": "fourty", "grateful": "greatful", "happened": "happend", "interest": "intrest", "minute": "minite", "neighbour": "nieghbour", "opinion": "opinon",
            "people": "poeple", "perhaps": "prehaps", "possible": "possable", "probably": "probly", "quarter": "quater",
            "remember": "rember", "sentence": "sentance", "strength": "strenth", "thought": "thougth", "together": "togather", "village": "villiage", "Wednesday": "Wensday", "written": "writen", "address": "adress", "answer": "anwser", "because": "becuase", "breakfast": "brekfast",
            "carriage": "carrage", "doubt": "dout", "enough": "enuff", "mother": "mothr",
            "evening": "evning", "familiar": "familar", "gentleman": "gentelman", "himself": "himslef", "honour": "honur",
            "journey": "jurney", "letter": "leter", "little": "litle", "morning": "mornin", "nothing": "nothin",
            "pleasure": "plesure", "question": "questoin", "should": "shoud", "something": "somthing", "surely": "shurely", "towards": "towords", "until": "untill", "usually": "usualy",
            "without": "witout", "world": "wrold", "young": "yung"}
DETS = "the|a|an|his|her|their|my|your|our|this|that"
TO_VERBS = "wanted|tried|began|seemed|ought|wished|hoped|meant|refused|decided|forgot|promised|needed|learned|managed|chose"
TRIVIAL = {"repeated word": 0.08, "word order": 0.14}     # most of the pool may be harder mistakes than these


def _case(src: str, new: str) -> str:
    return new[0].upper() + new[1:] if src[:1].isupper() and new else new


def mistakes(sentence: str, rng: random.Random) -> list[tuple[str, str, str]]:
    """Every way one mistake can be put into this sentence: (wrong sentence, kind, why it is wrong)."""
    out: list[tuple[str, str, str]] = []
    s = sentence

    def put(m: re.Match, new: str, kind: str, why: str) -> None:
        bad = s[:m.start()] + _case(m.group(0), new) + s[m.end():]
        if bad != s:
            out.append((bad, kind, why))

    for pat, fix, why in AGREE:
        for m in re.finditer(pat, s, flags=re.I if "I " not in pat else 0):
            if m.group(0)[0].isupper() and m.start() > 0 and not m.group(0).startswith("I"):
                continue
            put(m, fix(m), "agreement", why)
            break
    for m in re.finditer(r"\b(a|an) ([A-Za-z]+)", s):
        art, word = m.group(1), m.group(2)
        vowel = word[0].lower() in "aeiou" and not word.lower().startswith(("uni", "use", "usu", "one", "eu"))
        if word.lower().startswith("h") or (art.lower() == "an") != vowel:
            continue                                        # only where the book is surely right ("an hotel", "a irreligious")
        wrong = ("an" if art.lower() == "a" else "a")
        put(m, f"{_case(art, wrong)} {word}", "article", f"Before '{word}' the article is '{art.lower()}', "
                                                         f"because it {'starts with a vowel sound' if vowel else 'does not start with a vowel sound'}.")
        break
    for m in re.finditer(r"\b(had|has|have) ([a-z]+)\b", s):
        if m.group(2) in PARTICIPLES:
            verb, past = PARTICIPLES[m.group(2)]
            put(m, f"{m.group(1)} {past}", "verb form", f"After '{m.group(1)}' the form is '{m.group(2)}', not '{past}' "
                                                        f"(go/went/gone: '{verb}' works the same way).")
            break
    for m in re.finditer(rf"\b({'|'.join(NUMBERS)}) ([a-z]{{3,}}s)\b", s, flags=re.I):
        noun = m.group(2)
        if noun.endswith(("ss", "us", "is")):
            continue
        put(m, f"{m.group(1)} {noun[:-1]}", "plural", f"After '{m.group(1).lower()}' the noun is plural: '{noun}'.")
        break
    for m in re.finditer(r"\b(is|was|are|were|be|been|much|far|even|grew|became|seemed|looked|felt|no|any|still) "
                         r"([a-z]{3,}er) than\b", s):
        adj = m.group(2)
        if adj in ("other", "rather", "never", "ever", "neither", "either", "whether", "further", "under", "over", "after"):
            continue
        put(m, f"{m.group(1)} more {adj} than", "comparison", f"'{adj}' already compares; 'more {adj}' says it twice.")
        break
    for m in re.finditer(r"\b(ran|walked|spoke|moved|looked|turned|answered|worked|fought|rode|went|came|wrote|said) "
                         r"([a-z]{3,}ly)\b", s):
        adv = m.group(2)
        if adv.endswith(("ily", "lly", "bly")) or adv in ("only", "early", "likely", "daily", "family", "holy", "ugly", "lonely"):
            continue
        put(m, f"{m.group(1)} {adv[:-2]}", "adverb", f"'{m.group(1)}' is described by an adverb: '{adv}', not '{adv[:-2]}'.")
        break
    for m in re.finditer(r"\b(didn't|did not|don't|do not|wasn't|was not|couldn't|could not) ([a-z]+) (any|anything|anyone|anybody)\b", s):
        neg = {"any": "no", "anything": "nothing", "anyone": "no one", "anybody": "nobody"}[m.group(3)]
        put(m, f"{m.group(1)} {m.group(2)} {neg}", "double negative", f"'{m.group(1)}' already says no; with "
                                                                    f"'{neg}' it says it twice. The word is '{m.group(3)}'.")
        break
    for word, wrong, why in CONFUSED:
        m = re.search(rf"\b{re.escape(word)}\b", s, flags=re.I)
        if m:
            put(m, wrong, "word choice", why)
    past = {f: v[0] for f, v in IRREGULAR.items()} if IRREGULAR else {}
    for m in re.finditer(r"\b(he|she|they|we|I|you) ([a-z]+)\b", s):
        verb = m.group(2)
        base = past.get(verb) if verb not in ("was", "were", "had", "did", "lay", "found", "ground", "wound", "bound", "left",
                                               "felt", "meant", "led", "lit", "bit", "bet", "burst", "beat") else None
        if base is None and verb.endswith("ed") and len(verb) > 5:
            stem = verb[:-2]
            if stem[-1] not in "aeiouy" and stem[-2] not in "aeiouy" and stem[-1] != stem[-2] and not stem.endswith("ll"):
                base = stem                                 # walked -> walk, turned -> turn (never loved -> lov)
        if base and base != verb:
            put(m, f"{m.group(1)} {base}", "verb tense", f"The sentence tells what happened: '{m.group(1)} {verb}', not "
                                                          f"'{m.group(1)} {base}'.")
            break
    for m in re.finditer(rf"\b({DETS}) ([a-z]{{3,}})\b", s):
        if m.group(2) in ("same", "other", "most", "very", "more", "only", "first", "last", "next"):
            continue
        put(m, f"{m.group(2)} {m.group(1)}", "word order", f"'{m.group(1)}' comes before the word it goes with: "
                                                          f"'{m.group(1)} {m.group(2)}'.")
        break
    for m in re.finditer(rf"\b({TO_VERBS}) to ([a-z]+)\b", s):
        put(m, f"{m.group(1)} {m.group(2)}", "missing word", f"After '{m.group(1)}' the verb needs 'to': "
                                                            f"'{m.group(1)} to {m.group(2)}'.")
        break
    for m in re.finditer(r"\b(could|would|should|must|might) have\b", s):
        put(m, f"{m.group(1)} of", "word choice", f"It is '{m.group(1)} have' ('{m.group(1)}'ve' when spoken), never "
                                                  f"'{m.group(1)} of'.")
        break
    for m in re.finditer(r"\band I (was|were|had|went|did|could|would|saw|said|knew|thought|came|got|took|made)\b", s):
        put(m, f"and me {m.group(1)}", "pronoun", f"The one who {m.group(1)} is 'I', not 'me': 'me' never does the doing.")
        break
    for m in re.finditer(r"\bbetween you and me\b", s, flags=re.I):
        put(m, "between you and I", "pronoun", "After 'between' it is 'me': 'between you and me'.")
    for word, wrong in MISSPELT.items():
        m = re.search(rf"\b{word}\b", s)
        if m:
            put(m, wrong, "spelling", f"'{wrong}' is a misspelling of '{word}'.")
            break
    words = list(re.finditer(r"\b(the|and|of|to|was|in|that|it)\b", s))
    if words:
        m = rng.choice(words)
        put(m, f"{m.group(0)} {m.group(0).lower()}", "repeated word", f"'{m.group(0).lower()}' is written twice.")
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------------- the questions
def question(good: str, bad: str, kind: str, why: str, rng: random.Random, form: Optional[str] = None) -> dict[str, Any]:
    """One of four questions about a pair, with the options GaugeLM will choose between and the right one."""
    form = form or rng.choice(["choose", "judge", "fix", "spot"])
    if form == "choose":
        first_good = rng.random() < 0.5
        a, b = (good, bad) if first_good else (bad, good)
        right = "A" if first_good else "B"
        return {"form": form, "q": f"Which sentence is written correctly?\nA) {a}\nB) {b}", "options": ["A", "B"], "answer": right,
                "reveal": f"{right}. {why}"}
    if form == "judge":
        shown_good = rng.random() < 0.5
        shown = good if shown_good else bad
        right = "Yes" if shown_good else "No"
        reveal = "Yes, it is correct." if shown_good else f"No. {why} Correct: {good}"
        return {"form": form, "q": f"Is this sentence written correctly?\n{shown}", "options": ["Yes", "No"], "answer": right,
                "reveal": reveal}
    if form == "fix":
        return {"form": form, "q": f"Correct this sentence:\n{bad}", "options": [good, bad], "answer": good,
                "reveal": f"{good}\n({why})"}
    wrong_words = [w for w in re.findall(r"[\w']+", bad) if w not in re.findall(r"[\w']+", good)]
    spot = wrong_words[0] if wrong_words else bad.split()[0]
    others = [w for w in re.findall(r"[A-Za-z']+", bad) if w != spot and len(w) > 2]
    options = [spot] + rng.sample(others, min(3, len(others)))
    rng.shuffle(options)
    return {"form": "spot", "q": f"Which word is wrong in this sentence?\n{bad}", "options": options, "answer": spot,
            "reveal": f"'{spot}'. {why}"}


# ---------------------------------------------------------------------------------- the pool of pairs
STARTER = Path(__file__).parent / "data" / "pairs_starter.jsonl.gz"


def build(cfg: Any, texts: list[str], n: int = 1_000_000, seed: int = 7,
          progress: Optional[Callable[[int], None]] = None, starter: bool = True) -> dict[str, Any]:
    """Make up to `n` pairs from the library and keep them (gzipped) for the drills, your library's first, then the
    1,100,000 pairs that ship with Gauge (made the same way from 982 public-domain books). More text gives more."""
    rng = random.Random(seed)
    n = n if n and n > 0 else 10**12                    # 0: every distinct pair the library can give
    sents, _ = sentences(texts, rng, limit=50_000_000)
    datasets = Path(cfg.models_dir) / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    kinds: Counter = Counter()
    made = 0
    seen: set[tuple[str, str]] = set()
    rng.shuffle(sents)
    tmp = datasets / (POOL_FILE + ".building")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        # Up to `per` pairs from each sentence, of different kinds; the kind made least so far is taken first, so no
        # one mistake fills the pool, and the easy ones (a repeated word, two words swapped) are kept to a small share.
        per = 1                                  # pass 1 takes one pair a sentence, pass 2 a second, and so on
        from_sentence: Counter = Counter()
        while made < n and per <= 6:
            before = made
            for s in sents:
                if made >= n:
                    break
                if from_sentence[s] >= per or not 5 <= len(s.split()) <= 45:
                    continue
                options = mistakes(s, rng)
                options.sort(key=lambda o: kinds[o[1]])
                for bad, kind, why in options:
                    if (s, bad) in seen or (kind in TRIVIAL and kinds[kind] >= TRIVIAL[kind] * n):
                        continue
                    seen.add((s, bad))
                    from_sentence[s] += 1
                    q = question(s, bad, kind, why, rng)
                    fh.write(json.dumps({"id": made, "good": s, "bad": bad, "kind": kind, "why": why, **q}, ensure_ascii=False) + "\n")
                    kinds[kind] += 1
                    made += 1
                    if progress and made % 10_000 == 0:
                        progress(made)
                    break
            per += 1
            if made == before:
                break
        mine = made
        shipped = [STARTER] + sorted(STARTER.parent.glob("pairs_more_*.jsonl.gz"))   # 100,000 + 1,000,000 more
        for part in shipped if starter else []:
            if not part.exists():
                continue
            with gzip.open(part, "rt", encoding="utf-8") as src:
                for line in src:
                    r = json.loads(line)
                    r["id"] = made
                    r["from"] = "starter"
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    kinds[r["kind"]] += 1
                    made += 1
    tmp.replace(datasets / POOL_FILE)
    state = _load(datasets)
    state.update(pool=made, mine=mine, kinds=dict(kinds), built=time.strftime("%Y-%m-%d"), next=0)
    _save(datasets, state)
    msg = (f"Made {mine:,} right-and-wrong pairs from {len(sents):,} sentences of your library"
           + (f", plus {made - mine:,} pairs that ship with Gauge: {made:,} in all" if made > mine else "") + " ("
           + ", ".join(f"{v:,} {k}" for k, v in kinds.most_common()) + ").")
    if mine < n < 10**12:
        msg += f" Your library gave {mine:,} of the {n:,} asked for; every book you add gives more."
    return {"pairs": made, "mine": mine, "kinds": dict(kinds), "sentences": len(sents), "message": msg}


def _load(datasets: Path) -> dict[str, Any]:
    try:
        d = json.loads((Path(datasets) / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d.setdefault("pool", 0)
    d.setdefault("next", 0)                 # the next pair in the pool not yet asked
    d.setdefault("review", [])              # ids it got wrong, to ask again
    d.setdefault("history", [])             # one record per drill: how many right, by kind
    return d


def _save(datasets: Path, state: dict[str, Any]) -> None:
    Path(datasets).mkdir(parents=True, exist_ok=True)
    (Path(datasets) / STATE_FILE).write_text(json.dumps(state, indent=1), encoding="utf-8")


def _pool(datasets: Path, ids: set[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    try:
        with gzip.open(Path(datasets) / POOL_FILE, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["id"] in ids:
                    out[r["id"]] = r
                    if len(out) == len(ids):
                        break
    except OSError:
        pass
    return out


# ---------------------------------------------------------------------------------- answer, then reveal
def answer(model: Any, tok: Any, item: dict[str, Any]) -> str:
    """GaugeLM's own answer: the option it finds most likely as its reply. It is never shown the answer to do this."""
    from .words import _answer_logprob

    scores = [_answer_logprob(model, tok, item["q"], o) for o in item["options"]]
    return item["options"][int(np.argmax(scores))]


def feedback_row(item: dict[str, Any], said: str, right: bool) -> dict[str, Any]:
    """What it trains on after answering: the question, what it said, the mark, and the correct answer with why."""
    mark = "That is correct." if right else "That is wrong."
    shown = said if len(said) < 80 else said[:77] + "..."
    return {"task": f"pair:{item['form']}", "kind": item["kind"], "prompt": item["q"],
            "response": item["reveal"], "feedback": f"You answered: {shown}. {mark} The correct answer: {item['reveal']}",
            "right": right, "teacher": TEACHER, "licence": "your library", "id": item["id"]}


def drill(cfg: Any, model: Any, tok: Any, n: int = 1000, should_stop: Optional[Callable[[], bool]] = None,
          progress: Optional[Callable[[dict[str, Any]], None]] = None, step: int = 0,
          seconds: Optional[float] = None) -> dict[str, Any]:
    """Ask GaugeLM `n` questions (the ones it got wrong before first, then new ones), mark each, and keep the
    feedback for training. Returns how many it got right, by kind of mistake."""
    from .memfit import free, is_out_of_memory

    datasets = Path(cfg.models_dir) / "datasets"
    state = _load(datasets)
    if not state["pool"]:
        return {"asked": 0, "right": 0, "message": "There are no right-and-wrong pairs yet. Make them first."}
    review = list(state["review"])[: n // 3]
    fresh: list[int] = []
    nxt = int(state["next"])
    held_out = set(state.get("test_ids") or [])          # the self-test's pairs are never drilled or trained on
    while len(review) + len(fresh) < n and len(fresh) < state["pool"]:
        if nxt % state["pool"] not in held_out:
            fresh.append(nxt % state["pool"])
        nxt += 1
    items = _pool(datasets, set(review + fresh))
    order = [i for i in review + fresh if i in items]
    t0 = time.monotonic()
    asked = right = 0
    by: dict[str, list[int]] = {}
    wrong_ids: list[int] = []
    rows = []
    for i in order:
        if (should_stop and should_stop()) or (seconds is not None and time.monotonic() - t0 > seconds):
            break
        item = items[i]
        try:
            said = answer(model, tok, item)
        except Exception as e:
            if not is_out_of_memory(e):
                raise
            free(getattr(model, "xp", np))
            break
        ok = said == item["answer"]
        asked += 1
        right += ok
        by.setdefault(item["kind"], [0, 0])
        by[item["kind"]][0] += ok
        by[item["kind"]][1] += 1
        if not ok:
            wrong_ids.append(i)
        rows.append(feedback_row(item, said, ok))
        if progress and asked % 50 == 0:
            progress({"asked": asked, "right": right, "of": len(order), "latest": rows[-1]})
    done_review = set(order[:asked]) & set(review)
    state["review"] = [i for i in state["review"] if i not in done_review] + wrong_ids
    state["review"] = list(dict.fromkeys(state["review"]))[-20_000:]
    state["next"] = nxt if asked >= len(order) else (int(state["next"]) + max(0, asked - len(done_review)))
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": int(step), "asked": asked, "right": right,
           "by": {k: v for k, v in by.items()}}
    if asked:
        state["history"] = (state["history"] + [rec])[-300:]
    _save(datasets, state)
    path = datasets / ROWS_FILE
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) > MAX_ROWS:
            path.write_text("\n".join(lines[-MAX_ROWS:]) + "\n", encoding="utf-8")
    except OSError:
        pass
    msg = (f"Right or wrong: GaugeLM answered {asked:,} questions before seeing the answers and got {right:,} right "
           f"({right / asked:.0%}); then it was shown the correct answers. The {asked - right:,} it got wrong come back next time."
           if asked else "No questions were asked.")
    return {**rec, "message": msg, "latest": rows[-1] if rows else None}


def rows_for_training(datasets: Path) -> list[tuple[str, str]]:
    """The drilled questions as training rows: the question with the correct answer, and the marked attempt with the
    correct answer revealed. Ones it got wrong are included twice. Made from your library, by Gauge."""
    out: list[tuple[str, str]] = []
    try:
        with (Path(datasets) / ROWS_FILE).open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                out.append((f"chat:{r['prompt']}", r["response"]))
                out.append((f"chat:{r['prompt']}\n{r['feedback'].split(' The correct answer:')[0]}", r["feedback"]))
                if not r.get("right"):
                    out.append((f"chat:{r['prompt']}", r["response"]))
    except OSError:
        pass
    return out


TEST_FILE = "pairs_test.json"


def make_test(cfg: Any, n: int = 1000, seed: int = 123) -> list[dict[str, Any]]:
    """Set aside `n` pairs, spread over every kind of mistake and question, as GaugeLM's self-test. They are never
    drilled and never trained on, so the score measures what it has learned rather than what it has memorised."""
    datasets = Path(cfg.models_dir) / "datasets"
    state = _load(datasets)
    if not state["pool"]:
        return []
    rng = random.Random(seed)
    ids = sorted(rng.sample(range(state["pool"]), min(n, state["pool"])))
    items = _pool(datasets, set(ids))
    test = [items[i] for i in ids if i in items]
    (datasets / TEST_FILE).write_text(json.dumps(test, ensure_ascii=False), encoding="utf-8")
    state["test_ids"] = [t["id"] for t in test]
    state["review"] = [i for i in state["review"] if i not in set(state["test_ids"])]
    _save(datasets, state)
    return test


def self_test(cfg: Any, model: Any, tok: Any, step: int = 0, n: int = 1000) -> dict[str, Any]:
    """GaugeLM answers the held-out questions from its own likelihoods, never shown the answers, and is scored.
    Nothing it answers here is kept for training: the test only measures."""
    from .memfit import free, is_out_of_memory

    datasets = Path(cfg.models_dir) / "datasets"
    try:
        test = json.loads((datasets / TEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        test = make_test(cfg, n)
    test = test[:n]
    right, by = 0, {}
    t0 = time.monotonic()
    asked = 0
    for item in test:
        try:
            ok = answer(model, tok, item) == item["answer"]
        except Exception as e:
            if not is_out_of_memory(e):
                raise
            free(getattr(model, "xp", np))
            break
        asked += 1
        right += ok
        by.setdefault(item["kind"], [0, 0])
        by[item["kind"]][0] += ok
        by[item["kind"]][1] += 1
    chance = float(np.mean([1 / len(t["options"]) for t in test])) if test else 0.0
    rec = {"step": int(step), "asked": asked, "right": right, "score": round(right / asked, 4) if asked else None,
           "chance": round(chance, 3), "seconds": round(time.monotonic() - t0, 1), "by": by,
           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    state = _load(datasets)
    state["tests"] = (state.get("tests", []) + [rec])[-2000:]
    _save(datasets, state)
    return rec


def test_line(datasets: Path) -> str:
    tests = _load(Path(datasets)).get("tests") or []
    if not tests:
        return ""
    now, first = tests[-1], tests[0]
    line = (f"Self-test on {now['asked']:,} held-out pairs at step {now['step']:,}: {now['score']:.1%} right "
            f"(chance about {now['chance']:.0%})")
    if len(tests) > 1:
        best = max(tests, key=lambda t: t["score"] or 0)
        line += f"; {first['score']:.1%} at step {first['step']:,}; best {best['score']:.1%} at step {best['step']:,}"
    return line + "."


def summary(cfg: Any) -> dict[str, Any]:
    datasets = Path(cfg.models_dir) / "datasets"
    st = _load(datasets)
    hist = st["history"]
    line = f"{st['pool']:,} right-and-wrong pairs from your library" if st["pool"] else "No right-and-wrong pairs yet"
    if hist:
        last, first = hist[-1], hist[0]
        line += (f"; in its latest drill it answered {last['right'] / max(1, last['asked']):.0%} of {last['asked']:,} correctly "
                 f"before seeing the answers (chance about 40%)")
        if len(hist) > 1:
            line += f", {first['right'] / max(1, first['asked']):.0%} in its first"
        weak = sorted(((v[0] / max(1, v[1]), k) for k, v in last["by"].items() if v[1] >= 10))
        if weak:
            line += f". Weakest: {weak[0][1]} ({weak[0][0]:.0%})"
        line += f". {len(st['review']):,} it got wrong are waiting to be asked again"
    t = test_line(datasets)
    return {"pool": st["pool"], "history": hist, "review": len(st["review"]), "tests": st.get("tests", []),
            "line": line + "." + (" " + t if t else "")}
