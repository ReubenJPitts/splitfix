# splitfix

*A library that fixes incorrect word splits for improved fuzzy matching*

This library is a simple bayesian wrapper around the splitfix character-transformer models (which can be found here). It's designed to repair erroneous word boundaries in a query or target string that's being fuzzy-matched.

Using splitfix is very simple:

```python
from splitfix import BayesianSplitter

MODEL = 'reubenjpitts/splitfix_basic_latin'

splitter = BayesianSplitter(MODEL)
print(splitter.split("JeanPierre Dupont").split)   # 'jean pierre dupont'
```



## 1. The split splitfix fixes

A lot of fuzzy-matching is word-based and strong

. No matter how clever or optimized your algorithm,


A good fuzzy

```python
from rapidfuzz import fuzz

fuzz.token_sort_ratio("John Smith", "Smith John")                 # 100.0
fuzz.token_sort_ratio("John Vandenbergh", "Bergh, Johan Van Den")  # 44.4
```

The first pair is easy: same words, different order, and token-based scoring
handles it. The second pair is obviously the same person, but it scores 44.
"Vandenbergh" is one token on one side and three on the other, so the scorer
compares `vandenbergh` with `van`, `den` and `bergh` separately and none of
them match.

Most name matching works like this. Levenshtein, Jaro-Winkler, token sort and
token set all compare words, and it doesn't matter how clever or fast your
matcher is if the words were split in the wrong places before it starts.
People type names however they like: "JeanPierre" or "Jean-Pierre", "George RR
Martin" or "George R. R. Martin", "Al Rashid" or "Alrashid", and the odd
stray space, as in "Mari a Garcia".

splitfix fixes the split before you match. A character-level
ModernBERT, trained on millions of person names, estimates where the word
breaks should be. Those estimates are combined (Bayesianly) with the breaks the
user actually typed, so a deliberate "Van Der Berg" stays as three words while
a run-together "JeanPierre" gets pulled apart.

```python
from rapidfuzz import fuzz
from splitfix import BayesianSplitter

splitter = BayesianSplitter()
a = splitter.split("JeanPierre Dupont").split    # 'jean pierre dupont'
b = splitter.split("Dupont, Jean-Pierre").split  # 'dupont jean pierre'
fuzz.token_sort_ratio(a, b)                      # 100.0 (raw strings: 94.4)
```

Some names really are ambiguous: on its own, "vandenbergh" could be one word
or three. Instead of guessing, the splitter gives you the most likely
segmentations with their probabilities. `splitfix.match` scores every
plausible pair (each split with p >= 1%, plus the split as typed) and keeps
the best:

```python
from splitfix.match import Matcher, token_ratio

token_ratio("John Vandenbergh", "Bergh, Johan Van Den")  # 97.3 (raw strings: 44.4)
token_ratio("Mohammed Al Rashid", "Alrashid Mohammed")   # 100.0 (raw strings: 62.9)

m = Matcher()  # or Matcher(scorer=fuzz.WRatio, min_prob=0.005, ...)
m.compare("George RR Martin", "Martin, George R. R.")
# Match(score=100.0, split_a='george r r martin', split_b='martin george r r')
m.score_pairs(pairs)  # many pairs, split in one batch
```

It works alongside your matcher rather than replacing it. Run it first, then
use rapidfuzz or whatever you already have.

## Install

```bash
pip install -e .            # the package
pip install -e ".[match]"   # + rapidfuzz, for splitfix.match
pip install -e ".[train]"   # + what training_scripts/ needs
```

Install it editable (`-e`) from this repo. The default checkpoint is
`runs/modernbert-char/best` inside the repo, and it's found from the package's
location, so it works from any working directory. To use a different
checkpoint, pass `BayesianSplitter(ckpt=...)` or set
`SPLITFIX_CHECKPOINT`.

## Usage

```python
from splitfix import BayesianSplitter

splitter = BayesianSplitter()
r = splitter.split("George RR Martin")
r.split                    # 'george r r martin'
r.candidates               # [Candidate('george r r martin', prob=0.6829), Candidate('george rr martin', prob=0.2987), ...]
splitter.split_many(["George RR Martin", "JeanPierre Dupont"], k=3)
splitter.split("George RR Martin", min_prob=0.01)  # every split with p >= 1% instead of the top k
splitter.split("George RR Martin", include_input=False)  # the split as typed is a candidate unless you turn it off
splitter.explain("George RR Martin")   # per-position table showing the calculation
```

Or from the command line:

```bash
splitfix "George RR Martin" "Mari a Garcia" --explain
```

Two settings control how much weight your users' spacing gets. `p_miss` is the
chance they left out a break (the default of 0.1 assumes this is common), and
`p_spurious` is the chance they typed one that shouldn't be there (the default
of 0.001 assumes this is rare). With these defaults, a typed space is only
removed when the model is about 99.9% sure it doesn't belong. See
`examples/demo.py`, and the module docstrings for the maths.

## Layout

```
src/splitfix/
    normalize.py      raw text -> normalised chars + typed breaks (transform); shared with training
    model.py          checkpoint loading, P_model(break) per position (BreakModel, DEFAULT_CHECKPOINT)
    segmentation.py   words from breaks, exact top-k segmentations (Candidate, top_k)
    splitter.py       Bayesian correction of typed breaks (BayesianSplitter, SplitResult)
    match.py          rapidfuzz scoring over corrected splits (Matcher, token_ratio); optional
    __main__.py       command line
training_scripts/     data download, preprocessing, training, evaluation (not part of the package)
examples/             demo
data/, runs/          datasets and checkpoints (gitignored)
```

## Training

Run from the repo root, in order:

```bash
python -m training_scripts.load_paranames      # data/paranames_per.parquet
python -m training_scripts.process_paranames   # data/train.parquet, data/test.parquet
python -m training_scripts.train_model         # runs/modernbert-char/{best,last}
python -m training_scripts.model_stats         # test metrics of the best checkpoint
```
