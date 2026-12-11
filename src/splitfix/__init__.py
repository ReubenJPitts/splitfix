"""Bayesian word-boundary correction: restore and correct the word breaks in typed text.

The current model is trained on person names.

    from splitfix import BayesianSplitter

    splitter = BayesianSplitter()               # loads the default checkpoint
    r = splitter.split("George RR Martin")
    r.split                                     # 'george r r martin'
    r.candidates                                # top-k Candidate(split, prob, ...)
    splitter.split_many(["George RR Martin", "JeanPierre Dupont"], k=3)
    splitter.explain("George RR Martin")        # per-position table

Modules:
    normalize     raw name -> normalised characters + typed breaks (`transform`)
    model         checkpoint loading and P_model(break) per position (`BreakModel`)
    segmentation  words from breaks, top-k segmentations (`Candidate`, `top_k`)
    splitter      Bayesian combination of typed and model breaks (`BayesianSplitter`)
    match         rapidfuzz scoring over corrected splits (`Matcher`, `token_ratio`);
                  optional, needs rapidfuzz, so import it as splitfix.match
"""

from .model import CHECKPOINT_ENV, DEFAULT_CHECKPOINT, BreakModel, default_checkpoint
from .normalize import transform
from .segmentation import Candidate, to_words, top_k
from .splitter import BayesianSplitter, SplitResult, posterior

__all__ = [
    "BayesianSplitter",
    "BreakModel",
    "CHECKPOINT_ENV",
    "Candidate",
    "DEFAULT_CHECKPOINT",
    "SplitResult",
    "default_checkpoint",
    "posterior",
    "to_words",
    "top_k",
    "transform",
]
