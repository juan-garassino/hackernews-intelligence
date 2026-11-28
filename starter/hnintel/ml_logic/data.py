"""Load the stories, define the target, split by time.

viral = more than 100 points. num_comments, points and anything after posting are never features.
Splits (UTC): train < 2026-09-01, val 2026-09-04 .. 2026-10-20, test 2026-10-24 .. 2026-11-19. The 3-day gaps let the
history features of later parts use only settled posts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
THRESHOLD = 100
SPLITS = {"train": (None, "2026-09-01"), "val": ("2026-09-04", "2026-10-21"), "test": ("2026-10-24", "2026-11-20")}
AFTER_THE_FACT = {"points", "num_comments", "viral"}


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "stories.parquet").dropna(subset=["title"]).sort_values("created", ignore_index=True)
    df["time"] = pd.to_datetime(df.created, unit="s", utc=True)
    df["viral"] = (df.points > THRESHOLD).astype(int)
    df["domain"] = df.url.fillna("").str.extract(r"^https?://(?:www\.)?([^/:?#]+)", expand=False).fillna("").str.lower()
    df["author"] = df.author.fillna("")
    df["split"] = "gap"
    for name, (lo, hi) in SPLITS.items():
        m = df.time < pd.Timestamp(hi, tz="UTC")
        if lo:
            m &= df.time >= pd.Timestamp(lo, tz="UTC")
        df.loc[m, "split"] = name
    return df


def day(df: pd.DataFrame) -> np.ndarray:
    return df.time.dt.floor("D").to_numpy()
