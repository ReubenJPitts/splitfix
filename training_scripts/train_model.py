"""Train a character-level ModernBERT (random init) to predict word boundaries.

Input is data/train.parquet / data/test.parquet from process_paranames.py.
Each character is one token; token i is labelled 1 if a word boundary follows
it, else 0. The last character has no successor and gets -100 (ignored).
No [CLS]/[SEP]: the model only sees the characters.

A validation slice is carved off the training data for monitoring; the test
set is only evaluated once, at the end.

All settings live in Config. Interactive use:
    cfg = Config(epochs=1, train_limit=200_000)
    model, vocab = train(cfg)
"""

import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass

import polars as pl
import torch
from torch.utils.data import DataLoader
from transformers import (
    ModernBertConfig,
    ModernBertForTokenClassification,
    get_cosine_schedule_with_warmup,
)


@dataclass
class Config:
    # data
    train_path: str = "data/train.parquet"
    test_path: str = "data/test.parquet"
    out_dir: str = "runs/modernbert-char"
    val_size: int = 50_000
    train_limit: int | None = None  # use only the first N training rows (quick runs)
    max_len: int = 64
    min_char_freq: int = 10
    # model
    hidden_size: int = 256
    num_layers: int = 6
    num_heads: int = 4
    intermediate_size: int = 768
    dropout: float = 0.0
    # optimisation
    epochs: int = 20
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.02
    grad_clip: float = 1.0
    bf16: bool = True
    compile: bool = False
    num_workers: int = 2
    # logging
    log_every: int = 500
    eval_every: int = 5_000
    seed: int = 0


PAD, UNK = "[PAD]", "[UNK]"


# ---------- data ----------

def build_vocab(texts, min_freq: int) -> dict[str, int]:
    counts = Counter(ch for t in texts for ch in t)
    chars = sorted(ch for ch, n in counts.items() if n >= min_freq)
    return {PAD: 0, UNK: 1} | {ch: i + 2 for i, ch in enumerate(chars)}


class Collator:
    """Encodes and pads a batch of (text, labels) pairs."""

    def __init__(self, vocab: dict[str, int], max_len: int):
        self.vocab, self.max_len = vocab, max_len

    def __call__(self, batch: list[tuple[str, str]]) -> dict[str, torch.Tensor]:
        n = min(max(len(t) for t, _ in batch), self.max_len)
        input_ids = torch.zeros(len(batch), n, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        for i, (text, lab) in enumerate(batch):
            text = text[: self.max_len]
            k = len(text)
            input_ids[i, :k] = torch.tensor([self.vocab.get(c, 1) for c in text])
            labels[i, : k - 1] = torch.tensor([int(c) for c in lab[: k - 1]])
        return {"input_ids": input_ids, "attention_mask": (input_ids != 0).long(), "labels": labels}


class LengthGroupedBatches:
    """Batches of similar-length names, so little compute is spent on padding.

    Names average 14 chars but a random batch pads to its longest (~40), which
    wastes most of the GPU time. Each epoch: shuffle, cut into chunks of
    100 batches, sort each chunk by length, slice into batches, shuffle batches.
    """

    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool, seed: int, chunk: int = 100):
        self.lengths = torch.tensor(lengths)
        self.batch_size, self.shuffle, self.chunk = batch_size, shuffle, chunk
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        n, bs = len(self.lengths), self.batch_size
        idx = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        batches = []
        for c in idx.split(bs * self.chunk):
            c = c[self.lengths[c].argsort(stable=True)]
            batches += list(c.split(bs))
        order = torch.randperm(len(batches), generator=self.gen) if self.shuffle else range(len(batches))
        for i in order:
            yield batches[i].tolist()


def make_loader(df: pl.DataFrame, collator: Collator, cfg: Config, shuffle: bool) -> DataLoader:
    pairs = list(zip(df["text"].to_list(), df["labels"].to_list()))
    lengths = df["text"].str.len_chars().to_list()
    return DataLoader(
        pairs,
        batch_sampler=LengthGroupedBatches(lengths, cfg.batch_size, shuffle, cfg.seed),
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        # fork, not Python 3.14's default forkserver: workers inherit the parent's memory
        # instead of re-importing it, so this also works when run from an interactive
        # window (where everything lives in __main__) and skips pickling the dataset
        multiprocessing_context="fork" if cfg.num_workers > 0 else None,
    )


# ---------- model ----------

def build_model(vocab_size: int, cfg: Config) -> ModernBertForTokenClassification:
    config = ModernBertConfig(
        vocab_size=vocab_size,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=cfg.num_heads,
        intermediate_size=cfg.intermediate_size,
        max_position_embeddings=cfg.max_len,
        layer_types=["full_attention"] * cfg.num_layers,  # names are short: global attention everywhere
        attention_dropout=cfg.dropout,
        mlp_dropout=cfg.dropout,
        embedding_dropout=cfg.dropout,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=None,
        cls_token_id=None,
        sep_token_id=None,
        num_labels=2,
        id2label={0: "O", 1: "BREAK"},
        label2id={"O": 0, "BREAK": 1},
    )
    return ModernBertForTokenClassification(config)  # random init, no pretrained weights


# ---------- evaluation ----------

@torch.no_grad()
def evaluate(model, loader: DataLoader, cfg: Config, device: str) -> dict[str, float]:
    """Boundary precision/recall/F1, per-character accuracy and whole-name exact match."""
    model.eval()
    tp = fp = fn = correct = total = exact = names = 0
    loss_sum = 0.0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg.bf16):
            out = model(**batch)
        y = batch["labels"]
        mask = y != -100
        pred = out.logits.argmax(-1)
        loss_sum += out.loss.item() * len(y)
        tp += ((pred == 1) & (y == 1)).sum().item()
        fp += ((pred == 1) & (y == 0)).sum().item()
        fn += ((pred == 0) & (y == 1)).sum().item()
        correct += ((pred == y) & mask).sum().item()
        total += mask.sum().item()
        exact += ((pred == y) | ~mask).all(-1).sum().item()
        names += len(y)
    model.train()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {
        "loss": loss_sum / names,
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / max(p + r, 1e-9),
        "char_acc": correct / max(total, 1),
        "exact_match": exact / names,
    }


def fmt(m: dict[str, float]) -> str:
    return " ".join(f"{k} {v:.4f}" for k, v in m.items())


# ---------- inference ----------

@torch.no_grad()
def split_names(model, vocab: dict[str, int], texts: list[str], max_len: int = 64) -> list[str]:
    """['petersmith'] -> ['peter smith']. Texts must already be normalised like process_paranames."""
    model.eval()
    device = next(model.parameters()).device
    batch = Collator(vocab, max_len)([(t, "0" * len(t)) for t in texts])
    logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
    pred = logits.argmax(-1).tolist()
    return ["".join(c + (" " if p and i < len(t) - 1 else "") for i, (c, p) in enumerate(zip(t, ps))) for t, ps in zip(texts, pred)]


# ---------- training ----------

def save(model, vocab: dict[str, int], cfg: Config, path: str):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    with open(f"{path}/vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    with open(f"{path}/train_config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)


def train(cfg: Config = Config()):
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_df = pl.read_parquet(cfg.train_path, columns=["text", "labels"])
    val_df, train_df = train_df.head(cfg.val_size), train_df.slice(cfg.val_size)  # already shuffled
    if cfg.train_limit:
        train_df = train_df.head(cfg.train_limit)

    vocab = build_vocab(train_df["text"], cfg.min_char_freq)
    collator = Collator(vocab, cfg.max_len)
    train_loader = make_loader(train_df, collator, cfg, shuffle=True)
    val_loader = make_loader(val_df, collator, cfg, shuffle=False)
    print(f"train {train_df.height}, val {val_df.height}, vocab {len(vocab)}")

    model = build_model(len(vocab), cfg).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    fwd = torch.compile(model) if cfg.compile else model

    # no weight decay on norms and biases
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=(0.9, 0.98),
        fused=device == "cuda",
    )
    total_steps = cfg.epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(cfg.warmup_ratio * total_steps), total_steps)

    best_f1, step, t0 = -1.0, 0, time.time()
    model.train()
    for epoch in range(cfg.epochs):
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg.bf16):
                loss = fwd(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.log_every == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
            if step % cfg.eval_every == 0 or step == total_steps:
                m = evaluate(model, val_loader, cfg, device)
                print(f"  val step {step}: {fmt(m)}")
                if m["f1"] > best_f1:
                    best_f1 = m["f1"]
                    save(model, vocab, cfg, f"{cfg.out_dir}/best")

    save(model, vocab, cfg, f"{cfg.out_dir}/last")

    # final, one-off evaluation of the best checkpoint on the held-out test set
    # use_kernels=False: transformers 5 otherwise downloads Hub kernels for RoPE/GELU on load
    best = ModernBertForTokenClassification.from_pretrained(f"{cfg.out_dir}/best", use_kernels=False).to(device)
    test_df = pl.read_parquet(cfg.test_path, columns=["text", "labels"])
    m = evaluate(best, make_loader(test_df, collator, cfg, shuffle=False), cfg, device)
    print(f"TEST (best val checkpoint): {fmt(m)}")
    with open(f"{cfg.out_dir}/test_metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    return best, vocab


if __name__ == "__main__":
    model, vocab = train(Config())
    print(split_names(model, vocab, ["petersmith", "jeanpierredupont", "mariadelcarmengarcia"]))
