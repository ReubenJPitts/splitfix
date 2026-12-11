import json

import polars as pl
import torch
from transformers import ModernBertForTokenClassification

from training_scripts.train_model import Collator, Config, evaluate, make_loader

CKPT = "runs/modernbert-char/best"
device = "cuda" if torch.cuda.is_available() else "cpu"

# load the model plus the vocab and config it was trained with
model = ModernBertForTokenClassification.from_pretrained(CKPT, use_kernels=False).to(device)
with open(f"{CKPT}/vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)
with open(f"{CKPT}/train_config.json") as f:
    cfg = Config(**json.load(f))

test_df = pl.read_parquet(cfg.test_path, columns=["text", "labels"])
loader = make_loader(test_df, Collator(vocab, cfg.max_len), cfg, shuffle=False)
metrics = evaluate(model, loader, cfg, device)

print(f"{CKPT} on {cfg.test_path} ({test_df.height:,} names)")
for k, v in metrics.items():
    print(f"  {k:12s} {v:.4f}")
