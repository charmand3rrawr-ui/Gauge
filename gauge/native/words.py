"""Word school: GaugeLM learns words from the passages they are used in, and learns to define them.

A language model gets its sense of a word from the company the word keeps. Plain training already does
some of that: predicting the next piece of text forces it to notice how words are used. This module adds
exercises that point it straight at single words and the passage around them, made by Gauge itself from
your library, so they work with no other model teaching it:

* **Fill the gap**: a passage from your library with one word taken out; the answer is that word. The
  model has to read *both* sides of the gap, which next-piece prediction alone never asks of it.
* **Use it**: "Write a sentence that uses the word X", answered with a real sentence from your library.
* **What it means here**: the passage, the word, and the meaning that fits *this* use of it.
* **Which meaning**: the same, as a choice between the word's meanings (or other words' meanings), so it
  learns to tell one sense from another by the passage around it.
* **Define it**: the word's meanings, with an example and what it is a kind of.
* **Which word**: a meaning; the answer is the word.

Meanings come from a dictionary, the Open English WordNet (free, CC BY 4.0), which Gauge downloads once
when you ask (about 11 MB), and from your own glossary: the words you invent for your stories, which no
dictionary has. Without either, the gap and sentence exercises still run.

Which meaning fits a passage is decided by a simple rule (the words of the passage against the words of
each meaning and its examples, and whether the word follows "the" or "to"). Where the rule is not sure,
no meaning exercise is made for that passage: a wrong lesson is worse than none.

**The word quiz** measures whether it is working: passages kept out of the exercises, each with a gap and
five words that could fill it, and each word with four meanings, one right. GaugeLM's own likelihoods
pick an answer (nothing is generated, so it is exact and repeatable). Chance is 20% and 25%.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import random
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger(__name__)

DICT_URL = "https://en-word.net/static/english-wordnet-2025.xml.gz"
DICT_HOSTS = {"en-word.net"}
DICT_NAME = "Open English WordNet 2025"
DICT_CREDIT = "Open English WordNet (en-word.net), CC BY 4.0"
DICT_MAX_MB = 60
ROWS_FILE = "wordwork.jsonl"
STATE_FILE = "words_state.json"
QUIZ_FILE = "word_quiz.json"
MAX_ROWS = 40_000                # the exercise file keeps the newest this many
TEACHER = "Gauge (from your library)"
POS = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}

STOP = set("""a about above after again against all almost also am an and any are aren as at be because been before being
below between both but by can cannot could couldn did didn do does doesn doing don down during each either else even ever
every few for from further had hadn has hasn have haven having he her here hers herself him himself his how however i if in
into is isn it its itself just least less let like ll made make many may me might more most much must mustn my myself near
neither never no nor not now of off often on once one only or other others ought our ours ourselves out over own perhaps
quite rather re really same say said says shall shan she should shouldn since so some still such than that the their theirs
them themselves then there therefore these they this those though through thus till to too toward towards under until up
upon us very was wasn we well were weren what whatever when where whether which while who whom whose why will with within
without won would wouldn yet you your yours yourself yourselves ve thee thou thy thine shall upon""".split())
DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "his", "her", "their", "its", "my", "your", "our", "every",
               "some", "each", "no", "any", "another"}
VERB_CUES = {"to", "will", "would", "can", "could", "should", "must", "might", "may", "did", "does", "do", "shall", "not"}


SUBJECTS = {"i", "he", "she", "they", "we", "you", "who", "it"}
# Irregular past forms (the plain rules below cannot find these): form -> the verb a dictionary lists.
IRREGULAR = {}
for _verb, _forms in {
    "arise": "arose arisen", "awake": "awoke awoken", "be": "was were been", "bear": "bore borne born", "beat": "beaten",
    "become": "became", "begin": "began begun", "bend": "bent", "bet": "bet", "bid": "bade bidden", "bind": "bound",
    "bite": "bit bitten", "bleed": "bled", "blow": "blew blown", "break": "broke broken", "breed": "bred", "bring": "brought",
    "build": "built", "burn": "burnt", "burst": "burst", "buy": "bought", "catch": "caught", "choose": "chose chosen",
    "cling": "clung", "come": "came", "creep": "crept", "deal": "dealt", "dig": "dug", "do": "did done", "draw": "drew drawn",
    "dream": "dreamt", "drink": "drank drunk", "drive": "drove driven", "dwell": "dwelt", "eat": "ate eaten",
    "fall": "fell fallen", "feed": "fed", "feel": "felt", "fight": "fought", "find": "found", "flee": "fled", "fling": "flung",
    "fly": "flew flown", "forbid": "forbade forbidden", "forget": "forgot forgotten", "forgive": "forgave forgiven",
    "freeze": "froze frozen", "get": "got gotten", "give": "gave given", "go": "went gone", "grind": "ground",
    "grow": "grew grown", "hang": "hung", "have": "had", "hear": "heard", "hide": "hid hidden", "hold": "held",
    "keep": "kept", "kneel": "knelt", "know": "knew known", "lay": "laid", "lead": "led", "lean": "leant", "leap": "leapt",
    "learn": "learnt", "leave": "left", "lend": "lent", "lie": "lay lain", "light": "lit", "lose": "lost", "make": "made",
    "mean": "meant", "meet": "met", "ride": "rode ridden", "ring": "rang rung", "rise": "rose risen", "run": "ran",
    "say": "said", "see": "saw seen", "seek": "sought", "sell": "sold", "send": "sent", "shake": "shook shaken",
    "shine": "shone", "shoot": "shot", "show": "shown", "shrink": "shrank shrunk", "sing": "sang sung", "sink": "sank sunk",
    "sit": "sat", "slay": "slew slain", "sleep": "slept", "slide": "slid", "sling": "slung", "slink": "slunk", "smite": "smote smitten",
    "speak": "spoke spoken", "speed": "sped", "spend": "spent", "spin": "spun", "spit": "spat", "spring": "sprang sprung",
    "stand": "stood", "steal": "stole stolen", "stick": "stuck", "sting": "stung", "stink": "stank stunk", "stride": "strode stridden",
    "strike": "struck stricken", "string": "strung", "strive": "strove striven", "swear": "swore sworn", "sweep": "swept",
    "swim": "swam swum", "swing": "swung", "take": "took taken", "teach": "taught", "tear": "tore torn", "tell": "told",
    "think": "thought", "throw": "threw thrown", "tread": "trod trodden", "understand": "understood", "wake": "woke woken",
    "wear": "wore worn", "weave": "wove woven", "weep": "wept", "win": "won", "wind": "wound", "wring": "wrung",
    "write": "wrote written",
}.items():
    for _f in _forms.split():
        IRREGULAR.setdefault(_f, []).append(_verb)


# ---------------------------------------------------------------------------------- word forms
def base_forms(word: str) -> list[str]:
    """The word and the forms a dictionary would list it under (walked -> walk, lanterns -> lantern,
    hurried -> hurry, running -> run). Plain rules: a guess list, checked against the dictionary."""
    w = word.lower().strip()
    out = [w]

    def add(x: str) -> None:
        if len(x) >= 2 and x not in out:
            out.append(x)

    for verb in IRREGULAR.get(w, []):
        add(verb)

    if w.endswith("ies") and len(w) > 4:
        add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        add(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        add(w[:-1])
    if w.endswith("ied") and len(w) > 4:
        add(w[:-3] + "y")
    for suf in ("ed", "ing", "er", "est"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            stem = w[: -len(suf)]
            add(stem)
            add(stem + "e")
            if len(stem) > 2 and stem[-1] == stem[-2]:        # running -> run, stopped -> stop
                add(stem[:-1])
            if suf in ("er", "est") and stem.endswith("i"):     # happier -> happy
                add(stem[:-1] + "y")
    if w.endswith("ly") and len(w) > 4:
        add(w[:-2])
        if w.endswith("ily"):
            add(w[:-3] + "y")
    return out


def _content(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP]


# ---------------------------------------------------------------------------------- the dictionary
class Dictionary:
    """Meanings of words: your own glossary first, then the Open English WordNet when it has been added."""

    def __init__(self, models_dir: str | Path):
        self.dir = Path(models_dir) / "dictionary"
        self.db_path = self.dir / "words.sqlite"
        self.glossary_path = self.dir / "glossary.json"
        self._conn: Optional[sqlite3.Connection] = None

    # -- the downloaded dictionary
    def installed(self) -> bool:
        return self.db_path.exists() and self.db_path.stat().st_size > 0

    def _db(self) -> Optional[sqlite3.Connection]:
        if self._conn is None and self.installed():
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        return self._conn

    def info(self) -> dict[str, Any]:
        db = self._db()
        if db is None:
            return {"installed": False, "words": 0, "glossary": len(self.glossary())}
        words = db.execute("SELECT COUNT(DISTINCT word) FROM senses").fetchone()[0]
        meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
        return {"installed": True, "words": int(words), "name": meta.get("name", DICT_NAME),
                "credit": meta.get("credit", DICT_CREDIT), "glossary": len(self.glossary())}

    def build(self, xml_gz: str | Path) -> dict[str, Any]:
        """Turn the WordNet file (WN-LMF XML, gzipped) into a small table of words and their meanings."""
        entries: dict[str, str] = {}                     # entry id -> the word
        senses: list[tuple[str, str, str]] = []          # (word, pos, synset id), in the dictionary's order of senses
        synsets: dict[str, dict[str, Any]] = {}
        licence = ""
        with gzip.open(str(xml_gz), "rb") as fh:
            for _, el in ET.iterparse(fh, events=("end",)):
                tag = el.tag
                if tag == "LexicalEntry":
                    lemma = el.find("Lemma")
                    if lemma is not None:
                        word = (lemma.get("writtenForm") or "").strip()
                        pos = lemma.get("partOfSpeech") or ""
                        entries[el.get("id", "")] = word
                        for s in el.findall("Sense"):
                            senses.append((word.lower(), pos, s.get("synset", "")))
                    el.clear()
                elif tag == "Synset":
                    d = el.find("Definition")
                    synsets[el.get("id", "")] = {
                        "pos": el.get("partOfSpeech") or "", "def": (d.text or "").strip() if d is not None else "",
                        "ex": [(x.text or "").strip() for x in el.findall("Example")][:3],
                        "members": (el.get("members") or "").split(),
                        "kind_of": [r.get("target", "") for r in el.findall("SynsetRelation") if r.get("relType") in ("hypernym", "instance_hypernym")][:1]}
                    el.clear()
                elif tag == "Lexicon":
                    licence = el.get("license", "") or licence
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.db_path.with_suffix(".building")
        if tmp.exists():
            tmp.unlink()
        db = sqlite3.connect(str(tmp))
        db.execute("CREATE TABLE senses (word TEXT, n INTEGER, pos TEXT, definition TEXT, examples TEXT, synonyms TEXT, kind_of TEXT)")
        db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        order: dict[str, int] = defaultdict(int)
        rows = []
        for word, pos, sid in senses:
            syn = synsets.get(sid)
            if not syn or not syn["def"] or not word:
                continue
            order[word] += 1
            others = [entries.get(m, "") for m in syn["members"]]
            others = [o for o in others if o and o.lower() != word][:4]
            kind = ""
            if syn["kind_of"]:
                parent = synsets.get(syn["kind_of"][0])
                if parent and parent["members"]:
                    kind = entries.get(parent["members"][0], "")
            rows.append((word, order[word], POS.get(syn["pos"] or pos, pos), syn["def"], json.dumps(syn["ex"]),
                         json.dumps(others), kind))
        db.executemany("INSERT INTO senses VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        db.execute("CREATE INDEX senses_word ON senses(word)")
        db.executemany("INSERT INTO meta VALUES (?, ?)", [("name", DICT_NAME), ("credit", DICT_CREDIT), ("licence", licence),
                                                         ("built", time.strftime("%Y-%m-%d"))])
        db.commit()
        db.close()
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        os.replace(tmp, self.db_path)
        return {"words": len(order), "meanings": len(rows)}

    # -- your own words
    def glossary(self) -> dict[str, str]:
        try:
            d = json.loads(self.glossary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}

    def add(self, word: str, meaning: str) -> None:
        word, meaning = word.strip(), " ".join(meaning.split())
        if not word or not meaning:
            raise ValueError("Give the word and what it means.")
        g = self.glossary()
        g[word] = meaning
        self.dir.mkdir(parents=True, exist_ok=True)
        self.glossary_path.write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf-8")

    def remove(self, word: str) -> bool:
        g = self.glossary()
        hit = next((k for k in g if k.lower() == word.strip().lower()), None)
        if hit is None:
            return False
        del g[hit]
        self.glossary_path.write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf-8")
        return True

    # -- looking a word up
    def senses(self, word: str, limit: int = 8) -> list[dict[str, Any]]:
        """The meanings of a word, your glossary's first, in the dictionary's order (commonest first)."""
        out: list[dict[str, Any]] = []
        mine = {k.lower(): v for k, v in self.glossary().items()}
        if word.strip().lower() in mine:
            out.append({"word": word.strip(), "pos": "your word", "definition": mine[word.strip().lower()], "examples": [],
                        "synonyms": [], "kind_of": "", "source": "your glossary"})
        db = self._db()
        if db is None:
            return out
        # Every form the word could be (stole: the noun "stole", and the verb "steal"), the word itself first, so a
        # word that could be more than one thing is seen to be ambiguous rather than guessed.
        for form in base_forms(word):
            rows = db.execute("SELECT word, pos, definition, examples, synonyms, kind_of FROM senses WHERE word = ? ORDER BY n LIMIT ?",
                              (form, limit)).fetchall()
            out += [{"word": r[0], "pos": r[1], "definition": r[2], "examples": json.loads(r[3]), "synonyms": json.loads(r[4]),
                     "kind_of": r[5], "source": DICT_CREDIT} for r in rows]
            if len(out) >= limit * 2:
                break
        return out

    def random_meanings(self, rng: random.Random, n: int, pos: str = "", avoid: str = "") -> list[str]:
        """Meanings of other words, to stand beside the right one in a choice."""
        db = self._db()
        if db is None:
            return []
        total = db.execute("SELECT MAX(rowid) FROM senses").fetchone()[0] or 0
        out: list[str] = []
        tries = 0
        while len(out) < n and tries < n * 30 and total:
            tries += 1
            r = db.execute("SELECT word, pos, definition FROM senses WHERE rowid = ?", (rng.randint(1, total),)).fetchone()
            if not r or r[0] == avoid or (pos and r[1] != pos) or " " in r[0] or r[2] in out or len(r[2]) > 160:
                continue
            out.append(r[2])
        return out


def fetch_dictionary(models_dir: str | Path, get: Any = None) -> dict[str, Any]:
    """Download the Open English WordNet (about 11 MB) from its own site and build Gauge's word table from it."""
    from urllib.parse import urlparse

    from .. import dryrun

    d = Dictionary(models_dir)
    if os.environ.get("GAUGE_OFFLINE"):
        return {"ok": False, "message": "Gauge is set to stay offline, so the dictionary was not downloaded."}
    if dryrun.is_dry_run():
        dryrun.hold("download the dictionary", DICT_URL)
        return {"ok": False, "message": "Dry run: would download the dictionary from en-word.net."}
    if urlparse(DICT_URL).hostname not in DICT_HOSTS:
        return {"ok": False, "message": "The dictionary's address is not one Gauge trusts."}
    import requests

    d.dir.mkdir(parents=True, exist_ok=True)
    part = d.dir / "download.xml.gz"
    try:
        r = (get or requests.get)(DICT_URL, stream=True, timeout=60, allow_redirects=True)
        if urlparse(getattr(r, "url", DICT_URL) or DICT_URL).hostname not in DICT_HOSTS:
            return {"ok": False, "message": "The dictionary's site sent Gauge somewhere else, so nothing was downloaded."}
        if r.status_code != 200:
            return {"ok": False, "message": f"The dictionary's site answered with an error ({r.status_code}). Try again later."}
        size = 0
        with part.open("wb") as fh:
            for chunk in r.iter_content(1 << 16):
                size += len(chunk)
                if size > DICT_MAX_MB * 1e6:
                    raise ValueError("the download was far larger than the dictionary should be")
                fh.write(chunk)
        got = d.build(part)
    except Exception as e:
        return {"ok": False, "message": f"Could not get the dictionary: {e}"}
    finally:
        if part.exists():
            part.unlink()
    return {"ok": True, **got, "message": f"The dictionary is ready: {got['words']:,} words and {got['meanings']:,} meanings "
                                          f"({DICT_CREDIT}). GaugeLM's word exercises now include what words mean."}


# ---------------------------------------------------------------------------------- your library, sentence by sentence
SENT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'\u201d\u2019]))\s+(?=[\"'\u201c\u2018]?[A-Z])")


def sentences(texts: list[str], rng: random.Random, limit: int = 30_000) -> tuple[list[str], list[int]]:
    """Sentences from the library, spread across it (a sample of paragraphs when it is large), in order within each
    paragraph, and the paragraph each came from: a word's surroundings never reach into another paragraph."""
    paras: list[list[str]] = []
    for t in texts:
        for p in re.split(r"\n\s*\n", t):
            p = " ".join(p.split())
            if len(p) < 40 or p.startswith(("#", "<")):
                continue
            p = p.replace("_", "")                             # _italics_ in plain-text books
            parts: list[str] = []
            for piece in SENT.split(p):
                if parts and re.search(r"\b(Mr|Mrs|Ms|Dr|St|Mt|Capt|Col|Gen|Lt|Sgt|Rev|Prof)\.$", parts[-1]):
                    parts[-1] += " " + piece                    # "Mrs. Bennet" is one sentence, not two
                else:
                    parts.append(piece)
            paras.append([x.strip() for x in parts if 3 <= len(x.split()) <= 60])
    out: list[str] = []
    where: list[int] = []
    order = list(range(len(paras)))
    rng.shuffle(order)
    for i in order:
        out.extend(paras[i])
        where.extend([i] * len(paras[i]))
        if len(out) >= limit:
            break
    return out, where


class Library:
    """Where each word is used in the library: the sentences, and the sentences either side of them."""

    def __init__(self, sents: list[str] | tuple[list[str], list[int]], paras: Optional[list[int]] = None):
        if isinstance(sents, tuple):
            sents, paras = sents
        self.sents = sents
        self.paras = paras if paras is not None else list(range(len(sents)))     # unknown: each sentence on its own
        self.where: dict[str, list[int]] = defaultdict(list)
        self.count: Counter = Counter()
        capital: Counter = Counter()
        for i, s in enumerate(sents):
            for j, m in enumerate(re.finditer(r"[A-Za-z][a-z]+(?:-[a-z]+)?", s)):
                tok = m.group(0)
                low = tok.lower()
                if len(low) < 4 or low in STOP:
                    continue
                if tok[0].isupper():
                    if j > 0:
                        capital[low] += 1                # capitalised mid-sentence: probably a name
                    continue
                self.count[low] += 1
                if len(self.where[low]) < 40:
                    self.where[low].append(i)
        self.names = {w for w, n in capital.items() if n > self.count.get(w, 0)}

    def words(self, min_count: int = 2) -> list[str]:
        return [w for w, n in self.count.items() if n >= min_count and w not in self.names]

    def passage(self, i: int, max_words: int = 80) -> str:
        """The sentence, with the one before and the one after when there is room: the word's surroundings."""
        parts = [self.sents[i]]
        same = self.paras[i]
        if i > 0 and self.paras[i - 1] == same and len(" ".join([self.sents[i - 1]] + parts).split()) <= max_words:
            parts.insert(0, self.sents[i - 1])
        if i + 1 < len(self.sents) and self.paras[i + 1] == same and len(" ".join(parts + [self.sents[i + 1]]).split()) <= max_words:
            parts.append(self.sents[i + 1])
        return " ".join(parts)


def gap(passage: str, word: str) -> Optional[str]:
    """The passage with `word` (as a whole word, any case) taken out wherever it is, so the answer is never in sight."""
    out, n = re.subn(rf"\b{re.escape(word)}\b", "____", passage, flags=re.I)
    return out if n else None


# ---------------------------------------------------------------------------------- which meaning fits
def choose_sense(word: str, passage: str, senses: list[dict[str, Any]]) -> tuple[Optional[dict[str, Any]], bool]:
    """(the meaning that fits this use of the word, whether the rule is sure). A rule, not a model: the kind of
    word (after "the" it is not a verb; after "to" it is) and how many words the passage shares with each meaning."""
    if not senses:
        return None, False
    if senses[0]["source"] == "your glossary":
        return senses[0], True
    m = re.search(rf"(\w+)\W+{re.escape(word)}\b", passage, flags=re.I)
    before = m.group(1).lower() if m else ""
    pool = senses
    if before in DETERMINERS:
        pool = [s for s in senses if s["pos"] in ("noun", "adjective")] or senses
    elif before in VERB_CUES or before in SUBJECTS:
        verbs = [s for s in senses if s["pos"] in ("verb", "adverb")]
        if not verbs:                            # "they stole out": a verb is wanted, and the dictionary offers none
            return None, False
        pool = verbs
    if len(pool) == 1:
        return pool[0], True
    ctx = set(_content(passage)) - set(base_forms(word))
    scored = []
    for s in pool:
        sig = set(_content(" ".join([s["definition"], *s["examples"], *s["synonyms"], s["kind_of"]]))) - set(base_forms(word))
        scored.append((len(ctx & sig), s))
    scored.sort(key=lambda x: -x[0])
    best, second = scored[0][0], scored[1][0] if len(scored) > 1 else 0
    return scored[0][1], best >= 2 and best >= second + 2


def meaning_line(word: str, s: dict[str, Any]) -> str:
    out = f'Here "{word}" means {s["definition"].rstrip(".")}.'
    if s.get("kind_of") and s["pos"] == "noun":
        out += f' It is a kind of {s["kind_of"]}.'
    return out


def definition(word: str, senses: list[dict[str, Any]], most: int = 3) -> str:
    parts = []
    for s in senses[:most]:
        line = f'{word} ({s["pos"]}): {s["definition"].rstrip(".")}.'
        if s.get("kind_of") and s["pos"] == "noun":
            line += f' A kind of {s["kind_of"]}.'
        if s.get("examples"):
            line += f' For example: "{s["examples"][0]}".'
        if s.get("synonyms"):
            line += " Similar: " + ", ".join(s["synonyms"][:3]) + "."
        parts.append(line)
    return "\n".join(parts)


# ---------------------------------------------------------------------------------- the exercises
PROMPTS = {
    "gap": "Fill the gap with the one missing word.\n\n{passage}",
    "use": 'Write a sentence that uses the word "{word}".',
    "meaning": 'What does "{word}" mean in this passage?\n\n{passage}',
    "choose": 'Which meaning does "{word}" have in this passage?\n\n{passage}\n\n{options}',
    "define": 'Define the word "{word}".',
    "which": "Which word means: {meaning}?",
}


def _load(datasets: Path) -> dict[str, Any]:
    try:
        d = json.loads((datasets / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d.setdefault("practised", {})        # word -> how many times it has had exercises
    d.setdefault("made", 0)
    d.setdefault("quiz", [])             # [{"at", "step", "gap", "meaning", ...}]
    return d


def _save(datasets: Path, state: dict[str, Any]) -> None:
    datasets.mkdir(parents=True, exist_ok=True)
    (datasets / STATE_FILE).write_text(json.dumps(state, indent=1), encoding="utf-8")


def _quiz_sentences(datasets: Path) -> set[str]:
    try:
        q = json.loads((datasets / QUIZ_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {item["sentence"] for item in q.get("gap", []) + q.get("meaning", [])}


def pick_words(lib: Library, d: Dictionary, state: dict[str, Any], n: int, rng: random.Random,
               hard: Optional[list[str]] = None) -> list[str]:
    """The words to practise: your glossary's words first, then the ones GaugeLM is most lost on, then words the
    dictionary knows, the less practised and the rarer first (a common word is learned from the reading itself)."""
    words = lib.words()
    if not words:
        return []
    practised = state["practised"]
    chosen: list[str] = []
    for g in d.glossary():
        if g.lower() in lib.count and g.lower() not in chosen:
            chosen.append(g.lower())
    for w in hard or []:
        if w in lib.count and w not in chosen:
            chosen.append(w)
    known = [w for w in words if w not in chosen]
    if d.installed():
        known = [w for w in known if d.senses(w, limit=1)] if len(known) < 4000 else known
    rng.shuffle(known)
    # The least practised first; among those, words that are not everywhere (those it learns from plain reading).
    known.sort(key=lambda w: (practised.get(w, 0), lib.count[w] > 50))
    for w in known:
        if len(chosen) >= n:
            break
        chosen.append(w)
    return chosen[:n]


def make_rows(lib: Library, d: Dictionary, words: list[str], want: int, rng: random.Random,
              skip: Optional[set[str]] = None) -> list[dict[str, Any]]:
    """Up to `want` exercises for the words, spread across the kinds, from the library and the dictionary."""
    skip = skip or set()
    rows: list[dict[str, Any]] = []
    with_meanings = d.installed() or bool(d.glossary())
    kinds = ["gap", "use", "meaning", "choose", "define", "which", "gap"] if with_meanings else ["gap", "use", "gap"]
    k = 0
    for w in words:
        idx = [i for i in lib.where.get(w, []) if lib.sents[i] not in skip]
        if not idx:
            continue
        senses = d.senses(w) if with_meanings else []
        rng.shuffle(idx)
        for i in idx[:4]:
            if len(rows) >= want:
                return rows
            kind = kinds[k % len(kinds)]
            k += 1
            passage = lib.passage(i)
            credit = "your library"
            if kind == "gap":
                g = gap(passage, w)
                if not g:
                    continue
                prompt, answer = PROMPTS["gap"].format(passage=g), w
            elif kind == "use":
                prompt, answer = PROMPTS["use"].format(word=w), lib.sents[i]
            elif not senses:
                g = gap(passage, w)
                if not g:
                    continue
                kind, prompt, answer = "gap", PROMPTS["gap"].format(passage=g), w
            elif kind in ("meaning", "choose"):
                s, sure = choose_sense(w, passage, senses)
                if not sure or s is None:
                    continue
                credit = s["source"]
                if kind == "meaning":
                    prompt, answer = PROMPTS["meaning"].format(word=w, passage=passage), meaning_line(w, s)
                else:
                    others = [o["definition"] for o in senses if o is not s][:2]
                    others += d.random_meanings(rng, 3 - len(others), s["pos"], avoid=w)
                    options = [s["definition"]] + others[:3]
                    rng.shuffle(options)
                    right = options.index(s["definition"]) + 1
                    listed = "\n".join(f"{n}) {o}" for n, o in enumerate(options, 1))
                    prompt = PROMPTS["choose"].format(word=w, passage=passage, options=listed)
                    answer = f"{right}) {s['definition']}"
            elif kind == "define":
                lemma = senses[0]["word"]                 # one dictionary word's meanings, never a mix of several
                same = [x for x in senses if x["word"] == lemma]
                lead = f'"{w}" is a form of "{lemma}".\n' if lemma.lower() != w.lower() else ""
                prompt, answer, credit = PROMPTS["define"].format(word=w), lead + definition(lemma, same), senses[0]["source"]
            else:                                         # which word
                s = senses[0]
                names = [s["word"]] + [x for x in s.get("synonyms", []) if " " not in x][:2]
                prompt, answer, credit = PROMPTS["which"].format(meaning=s["definition"].rstrip(".")), " or ".join(names), s["source"]
            rows.append({"task": f"word:{kind}", "word": w, "prompt": prompt, "response": answer, "teacher": TEACHER,
                         "licence": credit})
    return rows


def practise(cfg: Any, texts: list[str], want: int = 300, hard: Optional[list[str]] = None,
             progress: Any = None, seed: Optional[int] = None) -> dict[str, Any]:
    """One round of word exercises: pick words, make the exercises, add them to what GaugeLM trains on."""
    datasets = Path(cfg.models_dir) / "datasets"
    state = _load(datasets)
    rng = random.Random(seed if seed is not None else 4000 + int(state["made"]))
    d = Dictionary(cfg.models_dir)
    lib = Library(sentences(texts, rng))
    if not lib.sents:
        return {"rows": 0, "words": [], "message": "There is no library text to make word exercises from yet."}
    words = pick_words(lib, d, state, max(1, want // 3), rng, hard)
    rows = make_rows(lib, d, words, want, rng, skip=_quiz_sentences(datasets))
    path = datasets / ROWS_FILE
    datasets.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    _trim(path)
    used = Counter(r["word"] for r in rows)
    for w in used:
        state["practised"][w] = state["practised"].get(w, 0) + 1
    state["made"] = int(state["made"]) + len(rows)
    _save(datasets, state)
    kinds = Counter(r["task"].split(":")[1] for r in rows)
    if progress and rows:
        progress({"rows": len(rows), "latest": rows[-1], "kinds": dict(kinds)})
    say = {"gap": "fill-the-gap", "use": "use-it", "meaning": "what-it-means-here", "choose": "which-meaning",
           "define": "definition", "which": "which-word"}
    msg = (f"Made {len(rows)} word exercises from your library for {len(used)} words ("
           + ", ".join(f"{n} {say.get(k, k)}" for k, n in kinds.most_common()) + ").") if rows else \
        "No word exercises could be made from the library this time."
    if rows and not (d.installed() or d.glossary()):
        msg += " Add the dictionary to have it learn what words mean, too."
    return {"rows": len(rows), "words": list(used), "kinds": dict(kinds), "latest": rows[-1] if rows else None, "message": msg}


def _trim(path: Path) -> None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    if len(lines) > MAX_ROWS:
        path.write_text("\n".join(lines[-MAX_ROWS:]) + "\n", encoding="utf-8")


def rows_for_training(datasets: Path) -> list[tuple[str, str]]:
    """The word exercises as training rows. They are made from your library (and the dictionary), by Gauge, not by
    another model, so they are used even when GaugeLM learns from the library alone."""
    out: list[tuple[str, str]] = []
    try:
        with (Path(datasets) / ROWS_FILE).open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    out.append((f"chat:{r['prompt']}", r["response"]))
                except (ValueError, KeyError):
                    continue
    except OSError:
        pass
    return out


# ---------------------------------------------------------------------------------- the quiz
def make_quiz(cfg: Any, texts: list[str], n_gap: int = 40, n_meaning: int = 30, seed: int = 99) -> dict[str, Any]:
    """A fixed quiz from the library, kept apart from the exercises so it measures, rather than rehearses."""
    datasets = Path(cfg.models_dir) / "datasets"
    rng = random.Random(seed)
    lib = Library(sentences(texts, rng, limit=20_000))
    d = Dictionary(cfg.models_dir)
    words = lib.words(min_count=3)
    if len(words) < 20:
        return {"gap": [], "meaning": []}
    by_len: dict[int, list[str]] = defaultdict(list)
    for w in words:
        by_len[len(w)].append(w)
    rng.shuffle(words)
    quiz: dict[str, list[dict[str, Any]]] = {"gap": [], "meaning": []}
    used: set[int] = set()
    for w in words:
        if len(quiz["gap"]) >= n_gap:
            break
        i = rng.choice(lib.where[w])
        if i in used:
            continue
        g = gap(lib.passage(i), w)
        near = [x for L in range(len(w) - 2, len(w) + 3) for x in by_len.get(L, []) if x != w and x not in lib.passage(i).lower()]
        if not g or len(near) < 4:
            continue
        used.add(i)
        options = [w] + rng.sample(near, 4)
        rng.shuffle(options)
        quiz["gap"].append({"sentence": lib.sents[i], "prompt": PROMPTS["gap"].format(passage=g), "options": options, "answer": w})
    if d.installed():
        for w in words:
            if len(quiz["meaning"]) >= n_meaning:
                break
            senses = d.senses(w)
            i = rng.choice(lib.where[w])
            if not senses or i in used:
                continue
            s, sure = choose_sense(w, lib.passage(i), senses)
            if not sure or s is None:
                continue
            others = d.random_meanings(rng, 3, s["pos"], avoid=w)
            if len(others) < 3:
                continue
            used.add(i)
            options = [s["definition"]] + others
            rng.shuffle(options)
            quiz["meaning"].append({"sentence": lib.sents[i], "prompt": PROMPTS["meaning"].format(word=w, passage=lib.passage(i)),
                                    "options": [meaning_line(w, {**s, "definition": o, "kind_of": ""}) for o in options],
                                    "answer": meaning_line(w, {**s, "kind_of": ""}), "word": w})
    datasets.mkdir(parents=True, exist_ok=True)
    (datasets / QUIZ_FILE).write_text(json.dumps(quiz, ensure_ascii=False, indent=1), encoding="utf-8")
    return quiz


def _answer_logprob(model: Any, tok: Any, prompt: str, answer: str) -> float:
    """GaugeLM's average log-likelihood of `answer` as its reply to `prompt`, in the same form it is trained on."""
    from .backend import to_numpy

    head = tok.encode_chat(prompt)
    tail = tok.encode(answer) + [tok.eos]
    ids = (head + tail)[-(model.cfg.block_size + 1):]
    n = min(len(tail), len(ids) - 1)
    x = np.asarray([ids[:-1]])
    logits = to_numpy(model.forward(x)[0])[0].astype(np.float64)
    logits = logits - logits.max(axis=-1, keepdims=True)
    lp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    targets = ids[1:]
    picked = [lp[t, targets[t]] for t in range(len(targets) - n, len(targets))]
    return float(np.mean(picked))


def run_quiz(cfg: Any, model: Any, tok: Any, texts: Optional[list[str]] = None, step: int = 0,
             max_items: int = 70) -> dict[str, Any]:
    """Score the quiz with the model as it is, and remember the result."""
    datasets = Path(cfg.models_dir) / "datasets"
    try:
        quiz = json.loads((datasets / QUIZ_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        quiz = make_quiz(cfg, texts or []) if texts else {"gap": [], "meaning": []}
    from .memfit import free, is_out_of_memory

    out: dict[str, Any] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": int(step)}
    for part, chance in (("gap", 0.2), ("meaning", 0.25)):
        items = quiz.get(part, [])[:max_items]
        right = 0
        for item in items:
            try:
                scores = [_answer_logprob(model, tok, item["prompt"], o) for o in item["options"]]
            except Exception as e:
                if not is_out_of_memory(e):
                    raise
                free(getattr(model, "xp", np))
                break
            right += item["options"][int(np.argmax(scores))] == item["answer"]
        out[part] = round(right / len(items), 3) if items else None
        out[f"n_{part}"] = len(items)
        out[f"chance_{part}"] = chance
    state = _load(datasets)
    if out["gap"] is not None or out["meaning"] is not None:
        state["quiz"] = (state["quiz"] + [out])[-200:]
        _save(datasets, state)
    return out


def quiz_line(datasets: Path) -> str:
    """The quiz's trend, in a sentence."""
    hist = _load(Path(datasets))["quiz"]
    if not hist:
        return ""
    now, first = hist[-1], hist[0]
    parts = []
    if now.get("gap") is not None:
        p = f"it picks the right word for a gap {now['gap']:.0%} of the time (chance 20%"
        p += f"; {first['gap']:.0%} when first measured)" if len(hist) > 1 and first.get("gap") is not None else ")"
        parts.append(p)
    if now.get("meaning") is not None:
        p = f"it picks the right meaning of a word in a passage {now['meaning']:.0%} of the time (chance 25%"
        p += f"; {first['meaning']:.0%} when first measured)" if len(hist) > 1 and first.get("meaning") is not None else ")"
        parts.append(p)
    return ("Word quiz: " + "; ".join(parts) + ".") if parts else ""


def summary(cfg: Any) -> dict[str, Any]:
    datasets = Path(cfg.models_dir) / "datasets"
    state = _load(datasets)
    d = Dictionary(cfg.models_dir)
    info = d.info()
    rows = 0
    try:
        with (datasets / ROWS_FILE).open(encoding="utf-8") as fh:
            rows = sum(1 for _ in fh)
    except OSError:
        pass
    line = (f"{rows:,} word exercises made from your library for {len(state['practised']):,} words. "
            + (f"Dictionary: {info['words']:,} words ({DICT_CREDIT})." if info["installed"] else "No dictionary yet.")
            + (f" Your glossary: {info['glossary']} word{'' if info['glossary'] == 1 else 's'}." if info["glossary"] else ""))
    q = quiz_line(datasets)
    return {"rows": rows, "words": len(state["practised"]), "dictionary": info, "quiz": state["quiz"],
            "line": line + (" " + q if q else "")}
