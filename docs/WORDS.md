# Words and grammar: how GaugeLM learns them

Two things happen at the start of each training session, before GaugeLM trains. Neither uses another AI
model; Gauge makes both by rule from your library, so they run even when **Other models teach it** is
switched off.

## 1. Word school: words from their surroundings, and what they mean

Gauge picks words from your library (your own glossary words first, then the ones least practised) and
makes exercises from the passages they are used in:

| exercise | what GaugeLM sees | what it learns to answer |
|---|---|---|
| fill the gap | a passage from your library with the word taken out everywhere | the word |
| use it | "Write a sentence that uses the word X" | a real sentence from your library |
| what it means here | the passage and the word | the meaning that fits *this* use |
| which meaning | the passage, and three or four meanings | the right one |
| define it | "Define the word X" | its meanings, an example, what it is a kind of |
| which word | a meaning | the word |

The gap exercise is the one that teaches context: GaugeLM normally only predicts what comes *next*;
here it must use the words on *both* sides of the gap.

**Meanings** come from a dictionary, the Open English WordNet (127,000 words, free, CC BY 4.0), which
Gauge downloads once when you ask (`gauge native words --get-dictionary`, about 11 MB), and from your
**glossary** for words you invent (`gauge native words --add "Drowned Quarter" "the flooded part of the
city"`). Which meaning fits a passage is decided by a rule; when the rule is not sure (for example "they
stole out", where "stole" could be a scarf), no meaning exercise is made. A wrong lesson is worse than none.

**The word quiz** runs after each session: 40 passages with a gap and five words that could fill it, and
30 words with four meanings each, kept out of the exercises. GaugeLM picks from its own likelihoods,
nothing generated, so it is exact. Chance is 20% and 25%. The training window shows the trend.

## 2. Right and wrong: grammar and word-choice pairs

Each pair is a real sentence from your library and the same sentence with one mistake put in:
agreement ("they was"), articles ("a apple"), verb forms ("had went"), tense ("I walk" for "I walked"),
plurals ("two ship"), comparisons ("more bigger"), adverbs ("walked slow"), double negatives, pronouns
("and me went"), a missing "to", word order ("house the"), repeated words, misspellings, and words that
are easily mixed up (their/there, its/it's, to/too, then/than, affect/effect, peace/piece ...).

Every pair carries one of four questions: which sentence is right; is this sentence right; correct this
sentence; which word is wrong.

**It answers before it sees the answer.** GaugeLM's answer is the option it finds most likely as its
reply; the correct answer is not shown to it for this. Then it is marked, and what it trains on is the
question, what it answered, "That is correct." or "That is wrong.", and the correct answer with the
reason. Questions it got wrong come back first in the next sessions, and are trained on twice.

**How many.** Gauge ships with **1,100,000 pairs**: 100,000 starter pairs from 32 public-domain
novels and 1,000,000 more from 950 other public-domain books from Project Gutenberg (`gauge/native/data/pairs_starter_sources.json`
and `pairs_more_sources.json` list them). The first build copies them into GaugeLM's pool after your own pairs. On your computer it makes up to
**1,000,000 more** from your own library the first time it trains (`native.pairs_target`); how many it
can make depends on how much text the library has: about one to three pairs per sentence. Every session
drills 1,000 of them (`native.pair_drill`).

**How many from your library.** `native.pairs_target` is 0 by default, meaning every distinct pair your
library can give: one to three per sentence. Asking for more than that cannot be met with real pairs:
shuffling the same pair into new question forms only inflates the count. For scale, a billion distinct
pairs would need about all of Project Gutenberg as a library, and about 100 GB to keep them.

**It tests itself every 100 steps.** 1,000 pairs are set aside as a self-test and are never drilled or
trained on. While it trains in Studio, every 100 steps (`native.pair_test_every`) GaugeLM answers all
1,000 (`native.pair_test_size`) from its own likelihoods, without seeing the answers, and the score is
recorded. The training window shows the scores; chance is about 44% (most questions have two options).
Timed on a test machine: about 22 seconds for the tiny size and about a minute for small, every 100 steps.

A library sentence is taken to be right as written. Old books have old spelling and grammar, so the
rules skip cases where a book might be right in its own way (such as "an hotel").

## Settings and commands

| setting | default | |
|---|---|---|
| `native.word_exercises` | 300 | word exercises per session; 0 switches the word school off |
| `native.pair_drill` | 1000 | questions per session; 0 switches the drill off |
| `native.pairs_target` | 1,000,000 | pairs to make from your library |
| `native.pairs_starter` | on | include the 100,000 starter pairs |

```
.\gauge.bat native words --get-dictionary
.\gauge.bat native words --lookup lantern
.\gauge.bat native words --practise 300 --quiz
.\gauge.bat native pairs --build 1000000
.\gauge.bat native pairs --drill 1000
```

## What has and has not been measured

See the end of this page for the experiment run while this was built.
