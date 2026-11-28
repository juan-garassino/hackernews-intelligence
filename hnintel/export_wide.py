"""Export the inputs of the two-tower network for the GPU: title + the LightGBM's numeric features (metadata, author /
domain / URL history, queue), standardised on the training split → data/wide.parquet (then tar as hn_wide.tar).

    uv run python -m hnintel.export_wide && tar cf hn_wide.tar data/wide.parquet
    NEW_FEATURES=1 uv run python -m hnintel.export_wide && tar cf hn_wide_plus.tar data/wide.parquet   # + topics, events
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hnintel.ml_logic.data import DATA, load
import os

from hnintel.ml_logic.features import EVENT, HISTORY, META, QUEUE, TOPIC, assert_no_leak, events, history, metadata, queue, topics


def main() -> None:
    df = load()
    prior = df.loc[df.split == "train", "viral"].mean()
    X = pd.concat([metadata(df), history(df, prior), queue(df)], axis=1)[META + HISTORY + QUEUE]
    if os.getenv("NEW_FEATURES") == "1":  # + rising topics and same-event crowding (earlier stories only)
        emb = np.load(DATA / "minilm.npy", mmap_mode="r")
        order = pd.read_parquet(DATA / "stories.parquet", columns=["id"]).id.to_numpy()
        E = np.asarray(emb[pd.Series(np.arange(len(order)), index=order).loc[df.id.to_numpy()].to_numpy()], dtype=np.float32)
        X = pd.concat([X, topics(df, E, (df.split == "train").to_numpy())[TOPIC[1:]], events(df, E)[EVENT]], axis=1)
    assert_no_leak(list(X.columns))
    tr = (df.split == "train").to_numpy()
    mu, sd = X[tr].mean(), X[tr].std().replace(0, 1)
    F = ((X - mu) / sd).astype("float32")
    F.columns = [f"f_{c}" for c in F.columns]
    out = pd.concat([df[["id", "split", "title", "viral", "points"]].reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    out = out[out.split.isin(["train", "val", "test"])]
    out.to_parquet(DATA / "wide.parquet")
    print(out.shape, out.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
