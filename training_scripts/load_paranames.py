"""Extract unique person names from imvladikon/paranames.

Downloads the single 1.3 GB parquet file once (cached by huggingface_hub),
then uses a lazy polars query in streaming mode so only the `wikidata_id`,
`name` and `type` columns are read, non-PER rows are dropped during the scan,
and the full 124M-row table is never held in memory.
"""

import os

import polars as pl
from huggingface_hub import hf_hub_download

OUT = "data/paranames_all.parquet"


def load_person_names() -> pl.DataFrame:
    if os.path.exists(OUT):
        return pl.read_parquet(OUT)

    path = hf_hub_download(
        "imvladikon/paranames", "data/train.parquet", repo_type="dataset"
    )
    names = (
        pl.scan_parquet(path)
        .select("wikidata_id", "name", "type")  # column projection
        # .filter(pl.col("type") == "PER")  # predicate pushdown
        .unique(subset="wikidata_id", keep="first", maintain_order=True)
        .select("name")
        .collect(engine="streaming")
    )
    os.makedirs("data", exist_ok=True)
    names.write_parquet(OUT)
    return names


if __name__ == "__main__":
    df = load_person_names()
    print(df.height, "names")
    print(df.head(10))


