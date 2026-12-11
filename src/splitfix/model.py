"""The character-level break model: loading a checkpoint and getting P(break).

A checkpoint is a directory written by training_scripts/train_model.py:
`config.json` + `model.safetensors` (a ModernBertForTokenClassification) and
`vocab.json` (the char -> id map it was trained with). Each character is one
token; the logit pair at token i scores "no break" / "break" after char i.
"""

import json
import os

import torch
from transformers import ModernBertForTokenClassification

PAD, UNK = "[PAD]", "[UNK]"

CHECKPOINT_ENV = "SPLITFIX_CHECKPOINT"

# The best checkpoint from training, in this repo's (gitignored) runs/ folder.
# Resolved from the package's location, so it is found from any working
# directory when the package is installed editable (`pip install -e .`) from
# this repo: src/splitfix/ -> ../../runs/modernbert-char/best.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DEFAULT_CHECKPOINT = os.path.join(REPO_ROOT, "runs", "modernbert-char", "best")


def default_checkpoint() -> str:
    """$SPLITFIX_CHECKPOINT if set, else DEFAULT_CHECKPOINT."""
    return os.environ.get(CHECKPOINT_ENV) or DEFAULT_CHECKPOINT


class BreakModel:
    """Wraps a trained checkpoint and returns per-position break probabilities.

        bm = BreakModel()                       # default checkpoint
        bm.probs(["georgerrmartin"])            # [[p(g|e), p(e|o), ...]]

    Texts must already be normalised with `normalize.transform`.
    """

    def __init__(self, ckpt: str | None = None, device: str | None = None, batch_size: int = 1024):
        ckpt = ckpt or default_checkpoint()
        if not os.path.isfile(os.path.join(ckpt, "vocab.json")):
            raise FileNotFoundError(
                f"No checkpoint at {ckpt!r} (expected config.json, model.safetensors, vocab.json). "
                f"Pass ckpt=..., or set ${CHECKPOINT_ENV}."
            )
        self.ckpt = ckpt
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # use_kernels=False: otherwise transformers downloads Hub kernels on load
        self.model = ModernBertForTokenClassification.from_pretrained(ckpt, use_kernels=False)
        self.model.to(self.device).eval()
        with open(os.path.join(ckpt, "vocab.json"), encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)  # must be the vocab saved with the checkpoint
        self.max_len: int = self.model.config.max_position_embeddings

    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Token ids and attention mask, padded to the longest text (at most max_len chars)."""
        pad, unk = self.vocab[PAD], self.vocab[UNK]
        n = min(max(len(t) for t in texts), self.max_len)
        input_ids = torch.full((len(texts), n), pad, dtype=torch.long)
        for i, t in enumerate(texts):
            t = t[: self.max_len]
            input_ids[i, : len(t)] = torch.tensor([self.vocab.get(c, unk) for c in t])
        return {"input_ids": input_ids, "attention_mask": (input_ids != pad).long()}

    @torch.no_grad()
    def probs(self, texts: list[str]) -> list[list[float]]:
        """P(break after char i) for each text, i in 0..len(text)-2.

        Positions beyond max_len were never seen by the model and get 0.5 (no information).
        """
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            batch = {k: v.to(self.device) for k, v in self.encode(chunk).items()}
            logits = self.model(**batch).logits
            probs = logits.float().softmax(-1)[..., 1].tolist()  # column 1 = BREAK
            out += [(p + [0.5] * len(t))[: len(t) - 1] for t, p in zip(chunk, probs)]
        return out
