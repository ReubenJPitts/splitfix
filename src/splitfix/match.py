"""Fuzzy name matching on corrected word splits (needs rapidfuzz: pip install -e ".[match]").

Token-based scorers compare words, so they fail when two spellings of a name
are split differently:

    fuzz.token_ratio("John Vandenbergh", "Bergh, Johan Van Den")   # ~45
    token_ratio("John Vandenbergh", "Bergh, Johan Van Den")        # ~97

Each name is split by the BayesianSplitter, every pair of plausible
segmentations (prob >= min_prob, plus the split as typed) is scored, and the
best score wins. Names `normalize.transform` rejects (digits, brackets, ...)
are scored on the raw strings with rapidfuzz's default processing instead.

    from splitfix.match import Matcher, token_ratio

    token_ratio("JeanPierre Dupont", "Dupont, Jean-Pierre")   # default Matcher, loaded once
    m = Matcher(min_prob=0.005)
    m.score("George RR Martin", "Martin, George R. R.")
    m.score_pairs([("a", "b"), ...])                            # batched through the model
    m.compare("John Vandenbergh", "Bergh, Johan Van Den")       # Match(score, split_a, split_b)
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

try:
    from rapidfuzz import fuzz, utils
except ImportError as e:  # pragma: no cover
    raise ImportError(
        'splitfix.match needs rapidfuzz: pip install rapidfuzz (or pip install -e ".[match]")'
    ) from e

from .splitter import BayesianSplitter, SplitResult


@dataclass
class Match:
    """The best-scoring pair of segmentations for two names."""

    score: float
    split_a: str  # the segmentation of the first name that gave `score` (raw name if rejected)
    split_b: str


class Matcher:
    """Score name pairs with a rapidfuzz scorer over their plausible segmentations.

    splitter:       a BayesianSplitter; a default one is created if not given.
    scorer:         any rapidfuzz scorer taking (a, b); default fuzz.token_ratio.
    min_prob, k:    which segmentations to try per name (see BayesianSplitter.split_many).
    include_input:  always also try the split as typed.
    """

    def __init__(
        self,
        splitter: BayesianSplitter | None = None,
        scorer: Callable[..., float] = fuzz.token_ratio,
        min_prob: float | None = 0.01,
        k: int | None = None,
        include_input: bool = True,
    ):
        self.splitter = splitter if splitter is not None else BayesianSplitter()
        self.scorer = scorer
        self.min_prob, self.k, self.include_input = min_prob, k, include_input

    def _split_many(self, names: list[str]) -> list[SplitResult | None]:
        return self.splitter.split_many(names, k=self.k, min_prob=self.min_prob, include_input=self.include_input)

    def _best(self, a: str, b: str, ra: SplitResult | None, rb: SplitResult | None) -> Match:
        if ra is None or rb is None:
            return Match(self.scorer(a, b, processor=utils.default_process), a, b)
        return max(
            (Match(self.scorer(p.split, q.split), p.split, q.split) for p in ra.candidates for q in rb.candidates),
            key=lambda m: m.score,
        )

    def compare(self, a: str, b: str) -> Match:
        """Best score for one pair, with the segmentations that produced it."""
        ra, rb = self._split_many([a, b])
        return self._best(a, b, ra, rb)

    def score(self, a: str, b: str) -> float:
        """Best score (0-100) for one pair."""
        return self.compare(a, b).score

    def compare_pairs(self, pairs: Iterable[tuple[str, str]]) -> list[Match]:
        """compare() for many pairs, splitting all names in one batch."""
        pairs = list(pairs)
        names = list(dict.fromkeys(n for pair in pairs for n in pair))
        results = dict(zip(names, self._split_many(names)))
        return [self._best(a, b, results[a], results[b]) for a, b in pairs]

    def score_pairs(self, pairs: Iterable[tuple[str, str]]) -> list[float]:
        """score() for many pairs, splitting all names in one batch."""
        return [m.score for m in self.compare_pairs(pairs)]


_default: Matcher | None = None


def token_ratio(a: str, b: str) -> float:
    """fuzz.token_ratio on the best pair of corrected segmentations of a and b.

    Uses a default Matcher (and model), created on first call and reused.
    """
    global _default
    if _default is None:
        _default = Matcher()
    return _default.score(a, b)
