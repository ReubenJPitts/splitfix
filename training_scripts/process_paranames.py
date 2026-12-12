"""Turn person names into (text, labels) pairs for word-boundary training.

    name:   "Peter Smith"
    text:   "petersmith"
    labels: "000010000"     (len(text) - 1; labels[i] == "1" means a word
                             boundary between text[i] and text[i+1])

Reads data/paranames_per.parquet (from load_paranames.py), deduplicates on
(text, labels), shuffles, and writes columns name, text, labels to
data/test.parquet (TEST_SIZE rows) and data/train.parquet (the rest).

The split is by `text`: a text that occurs with different labels
("Aaron DeLoach" / "Aaron de Loach" -> "aarondeloach") lands entirely in one
split, so the test set never contains a string the model saw in training.

Normalisation (what counts as a break, what is folded or dropped)
lives in the package, splitfix.normalize, so the training data and
inference always use the same `transform`.
"""

import os

import polars as pl

from splitfix.normalize import transform

SRC = "data/paranames_all.parquet"
TRAIN = "data/train.parquet"
TEST = "data/test.parquet"
TEST_SIZE = 1_000_000
SEED = 0


def main() -> tuple[pl.DataFrame, pl.DataFrame]:
    names = pl.read_parquet(SRC)["name"].to_list()
    # transform never rejects; names under 2 chars have no labels to learn from
    rows = [(n, *r) for n in names if len((r := transform(n))[0]) >= 2]
    print(f"{len(names)} names -> {len(rows)} kept")
    df = pl.DataFrame(rows, schema=["name", "text", "labels"], orient="row")
    del names, rows
    df = df.unique(subset=["text", "labels"], keep="first", maintain_order=True)
    print(f"{df.height} unique (text, labels)")

    # shuffle, then take whole text groups for test until TEST_SIZE rows
    df = df.sample(fraction=1.0, shuffle=True, seed=SEED)
    groups = df.group_by("text", maintain_order=True).len()
    test_texts = groups.filter(pl.col("len").cum_sum() <= TEST_SIZE).select("text")
    test = df.join(test_texts, on="text", how="semi", maintain_order="left")
    train = df.join(test_texts, on="text", how="anti", maintain_order="left")

    os.makedirs("data", exist_ok=True)
    test.write_parquet(TEST)
    train.write_parquet(TRAIN)
    print(f"train {train.height}, test {test.height}")
    return train, test


if __name__ == "__main__":
    train, test = main()
    print(train.head(10))
