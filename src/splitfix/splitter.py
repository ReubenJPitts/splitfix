"""Correct the word breaks in a typed name by combining them with the model.

The word breaks a user typed ("George RR Martin") are treated as a noisy
observation of the true breaks; the model, which sees only the characters
("georgerrmartin"), supplies the prior. For each position i between two
characters, with m = P_model(break at i):

    P(true break | typed break)    = m (1 - p_miss) / [m (1 - p_miss) + (1 - m) p_spurious]
    P(true break | no typed break) = m p_miss       / [m p_miss       + (1 - m) (1 - p_spurious)]

p_miss     = P(no break typed | there is one), e.g. "RR" for "R R", "JeanPierre"
p_spurious = P(break typed | there is none),  e.g. "Mari a"

Defaults: missing a break is the common error (initials run together,
compound given names), so p_miss = 0.1. Typing a break where none belongs is
much rarer, and the user's spaces are often deliberate ("Van Der Berg" where
the model may prefer "vanderberg"), so p_spurious = 0.001: the model has to be
~99.9% sure there's no break before a typed space is removed.

With these, a missing break is restored when m > ~0.91 (R|R in
"georgerrmartin": m = 0.958 -> posterior 0.70), and a typed break is removed
only when m < ~0.0011 ("Mari a": m = 0.0003 -> posterior 0.22).

Top-k candidates (see segmentation.top_k) are ranked from the posteriors, so
"george rr martin" shows up as the runner-up even when the priors make
"george r r martin" lose. Candidates are ranked at 0.5 and don't depend on
`threshold`.
"""

import math
from dataclasses import dataclass, field

import polars as pl

from .model import BreakModel
from .normalize import transform
from .segmentation import EPS, Candidate, to_words, top_k


def posterior(m: float, observed: int, p_miss: float, p_spurious: float) -> float:
    """P(true break | model probability m, typed break observed in {0, 1})."""
    if observed:
        num, other = m * (1 - p_miss), (1 - m) * p_spurious
    else:
        num, other = m * p_miss, (1 - m) * (1 - p_spurious)
    return num / (num + other)


@dataclass
class SplitResult:
    """Everything computed for one name. Per-position lists have len(text) - 1 entries."""

    name: str                 # input as given
    text: str                 # normalised characters the model saw
    observed: list[int]       # 1 where the input had a break, per position between chars
    model_probs: list[float]  # P_model(break), per position
    posterior: list[float]    # P(break | model, observed), per position
    threshold: float
    candidates: list[Candidate] = field(default_factory=list)  # top-k segmentations

    @property
    def breaks(self) -> list[int]:
        return [int(p > self.threshold) for p in self.posterior]

    @property
    def words(self) -> list[str]:
        return to_words(self.text, self.breaks)

    @property
    def split(self) -> str:
        return " ".join(self.words)

    @property
    def changed(self) -> bool:
        """Did the correction add or remove any break the user typed?"""
        return self.breaks != self.observed


class BayesianSplitter:
    """Split typed names, combining the user's breaks with the model's.

        splitter = BayesianSplitter()
        r = splitter.split("George RR Martin")
        r.split                                     # 'george r r martin'
        r.candidates                                # top-k Candidate(split, prob, ...)
        splitter.split_many(["George RR Martin", "JeanPierre Dupont"], k=3)
        splitter.explain("George RR Martin")        # per-position table

    ckpt: checkpoint directory; defaults to model.default_checkpoint().
    """

    def __init__(
        self,
        ckpt: str | None = None,
        p_miss: float = 0.1,
        p_spurious: float = 0.001,
        threshold: float = 0.5,
        batch_size: int = 1024,
        device: str | None = None,
    ):
        self.p_miss, self.p_spurious = p_miss, p_spurious
        self.threshold = threshold
        self.break_model = BreakModel(ckpt, device=device, batch_size=batch_size)

    @property
    def device(self) -> str:
        return self.break_model.device

    def model_probs(self, texts: list[str]) -> list[list[float]]:
        """P_model(break after char i) for normalised texts, i in 0..len(t)-2."""
        return self.break_model.probs(texts)

    def posterior(self, m: float, observed: int) -> float:
        return posterior(m, observed, self.p_miss, self.p_spurious)

    def split_many(
        self,
        names: list[str],
        k: int | None = None,
        min_prob: float | None = None,
        include_input: bool = True,
    ) -> list[SplitResult | None]:
        """Split a list of raw names, with the most probable segmentations in .candidates.

        .candidates holds the top k, or those with prob >= min_prob, or with both
        given whichever is fewer (see segmentation.top_k). With neither, k = 5.
        The best segmentation is always included. With include_input, so is the
        segmentation the user typed, whatever its probability: it is added (in
        probability order) on top of the k / min_prob limits if they left it out.

        None for names `normalize.transform` rejects (digits, brackets, quotes, ...)
        or that have fewer than 2 characters.
        """
        if k is None and min_prob is None:
            k = 5
        prepared = [transform(n) for n in names]
        valid = [(i, *r) for i, r in enumerate(prepared) if r is not None]
        probs = self.model_probs([t for _, t, _ in valid]) if valid else []

        results: list[SplitResult | None] = [None] * len(names)
        for (i, text, obs), m in zip(valid, probs):
            observed = [int(c) for c in obs]
            post = [self.posterior(p, o) for p, o in zip(m, observed)]
            results[i] = SplitResult(
                name=names[i],
                text=text,
                observed=observed,
                model_probs=m,
                posterior=post,
                threshold=self.threshold,
                candidates=self._candidates(text, post, observed, k, min_prob, include_input),
            )
        return results

    @staticmethod
    def _candidates(text, post, observed, k, min_prob, include_input) -> list[Candidate]:
        cands = top_k(text, post, k, min_prob)
        if include_input and all(c.breaks != observed for c in cands):
            prob = math.prod(p if o else 1 - p for p, o in zip(post, observed))
            cands.append(Candidate(observed, to_words(text, observed), prob))
            cands.sort(key=lambda c: -c.prob)
        return cands

    def split(
        self,
        name: str,
        k: int | None = None,
        min_prob: float | None = None,
        include_input: bool = True,
    ) -> SplitResult | None:
        """Split one raw name; see split_many."""
        return self.split_many([name], k, min_prob, include_input)[0]

    def explain(self, name: str, show: bool = True) -> pl.DataFrame | None:
        """Per-position breakdown of the calculation, in odds form:

            posterior odds = prior odds (model)  x  likelihood ratio (typed input)
            prior odds     = m / (1 - m)
            LR if typed break     = (1 - p_miss) / p_spurious
            LR if no typed break  = p_miss / (1 - p_spurious)

        so every typed break multiplies the model's odds by the same large factor and
        every typed non-break by the same small one; a position flips only when the
        model's odds overcome that factor.
        """
        r = self.split(name)
        if r is None:
            if show:
                print(f"{name!r}: rejected by transform()")
            return None
        lr = {1: (1 - self.p_miss) / self.p_spurious, 0: self.p_miss / (1 - self.p_spurious)}
        rows = []
        for i, (m, o, post, b) in enumerate(zip(r.model_probs, r.observed, r.posterior, r.breaks)):
            prior_odds = m / max(1 - m, EPS)
            rows.append({
                "i": i,
                "gap": f"{r.text[i]}|{r.text[i + 1]}",
                "typed": o,
                "model_p": m,
                "prior_odds": prior_odds,
                "lik_ratio": lr[o],
                "post_odds": prior_odds * lr[o],
                "posterior": post,
                "break": b,
                "change": "added" if b > o else "removed" if b < o else "",
            })
        df = pl.DataFrame(rows)
        if show:
            print(f"{name!r} -> {r.split!r}   (p_miss={self.p_miss}, p_spurious={self.p_spurious}, "
                  f"threshold={self.threshold})")
            print(f"LR typed break = {lr[1]:.4g}, LR no typed break = {lr[0]:.4g}")
            shown = df.with_columns(pl.col(pl.Float64).map_elements(lambda x: f"{x:.3g}", return_dtype=pl.String))
            with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, tbl_hide_dataframe_shape=True,
                           tbl_hide_column_data_types=True, tbl_cell_alignment="RIGHT"):
                print(shown)
            print("top candidates:", r.candidates)
        return df
