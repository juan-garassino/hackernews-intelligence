"""Day 1: the dummy baseline and the metrics you'll report all week (PR-AUC, precision at 10 per day).

    uv run python -m hnintel.baseline
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score

from hnintel.ml_logic.data import load


def precision_at_10_per_day(d: pd.DataFrame, score: str) -> float:
    return float(d.sort_values(score, ascending=False).groupby(d.time.dt.floor("D")).head(10).groupby(d.time.dt.floor("D")).viral.mean().mean())


def main() -> None:
    df = load()
    fit, val = df[df.split == "train"], df[df.split == "val"].copy()  # keep the test split for the very end
    val["p"] = fit.viral.mean()
    print("viral rate (train)", round(fit.viral.mean(), 4))
    print("dummy on val: PR-AUC", round(average_precision_score(val.viral, val.p), 4), "precision@10/day", round(precision_at_10_per_day(val, "p"), 4))


if __name__ == "__main__":
    main()
