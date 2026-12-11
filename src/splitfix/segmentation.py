"""Segmentations of a text, and the k most probable ones given per-position P(break).

Treating positions as independent, the probability of a whole segmentation is
the product of the per-position probabilities (P(break) where it splits,
1 - P(break) where it doesn't). The best segmentation takes the more likely
option everywhere; the next ones flip the cheapest positions, where the cost
of a flip is log(P(best choice) / P(other choice)). The k best are found
exactly with a heap over sorted flip costs. Since they come out most probable
first, enumeration can also stop at a probability floor (min_prob) instead of
a count; the probabilities sum to 1, so at most 1/min_prob candidates pass it.
"""

import heapq
import math
from dataclasses import dataclass

EPS = 1e-12


def to_words(text: str, breaks: list[int]) -> list[str]:
    """Cut `text` into words; breaks[i] == 1 means a break between text[i] and text[i+1]."""
    words, start = [], 0
    for i, b in enumerate(breaks):
        if b:
            words.append(text[start : i + 1])
            start = i + 1
    return words + [text[start:]]


@dataclass
class Candidate:
    """One segmentation of a text and its probability."""

    breaks: list[int]
    words: list[str]
    prob: float  # product of per-position probabilities for this segmentation

    @property
    def split(self) -> str:
        return " ".join(self.words)

    def __repr__(self) -> str:
        return f"Candidate({self.split!r}, prob={self.prob:.4g})"


def top_k(
    text: str, probs: list[float], k: int | None = None, min_prob: float | None = None
) -> list[Candidate]:
    """The most probable segmentations of `text`, most probable first.

    probs[i] = P(break between text[i] and text[i+1]), positions independent.
    The best candidate thresholds every position at 0.5.

    Stops after k candidates, or at the first with prob < min_prob, whichever
    comes first; None means no limit of that kind (at least one must be given).
    The best candidate is always returned, even if it is below min_prob.
    """
    if k is None and min_prob is None:
        raise ValueError("give k, min_prob or both")
    k = math.inf if k is None else k
    best = [int(p > 0.5) for p in probs]
    p_best = [max(p if b else 1 - p, EPS) for p, b in zip(probs, best)]
    p_other = [max(1 - pb, EPS) for pb in p_best]
    base = sum(math.log(p) for p in p_best)
    # flip costs, cheapest first: cost[j] = log P(best) - log P(other) >= 0 at position order[j]
    order = sorted(range(len(probs)), key=lambda i: math.log(p_best[i]) - math.log(p_other[i]))
    cost = [math.log(p_best[i]) - math.log(p_other[i]) for i in order]

    def make(flipped: tuple[int, ...], total_cost: float) -> Candidate:
        breaks = best.copy()
        for j in flipped:
            breaks[order[j]] ^= 1
        return Candidate(breaks, to_words(text, breaks), math.exp(base - total_cost))

    # prob = exp(base - cost), so a candidate passes the floor iff its cost <= max_cost
    max_cost = base - math.log(min_prob) if min_prob else math.inf
    out = [make((), 0.0)]
    # enumerate subsets of flips in increasing total cost: from a subset ending at j,
    # either add j+1 or replace j by j+1 (each subset is reached exactly once)
    heap = [(cost[0], (0,))] if cost else []
    while heap and len(out) < k:
        c, flipped = heapq.heappop(heap)
        if c > max_cost:
            break  # the heap pops in increasing cost, so everything left is below min_prob
        out.append(make(flipped, c))
        j = flipped[-1]
        if j + 1 < len(cost):
            heapq.heappush(heap, (c + cost[j + 1], flipped + (j + 1,)))
            heapq.heappush(heap, (c - cost[j] + cost[j + 1], flipped[:-1] + (j + 1,)))
    return out
