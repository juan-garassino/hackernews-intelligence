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


def unhealthy(df: pd.DataFrame, version: str) -> tuple[pd.Series, dict]:
    """Training examples a version leaves out (only train/val rows; the test split is never touched).

    v2 "healthier": spam-like submitters (>= 50 posts, < 0.5% viral), domains that never go viral (>= 100 posts),
       titles under 3 words, mostly non-Latin titles, the same URL posted again within 30 days.
    v3: v2 + only the most recent 12 months of training data (drift).
    """
    fit = df.split.isin(["train", "val"])
    a = df[fit].groupby("author").viral.agg(["size", "mean"])
    spam_author = df.author.isin(a[(a["size"] >= 50) & (a["mean"] < 0.005)].index)
    d = df[fit & (df.domain != "")].groupby("domain").viral.agg(["size", "mean"])
    dead_domain = df.domain.isin(d[(d["size"] >= 100) & (d["mean"] == 0)].index)
    title = df.title.fillna("")
    short = title.str.split().str.len() < 3
    non_latin = title.map(lambda t: sum(ord(c) > 0x24F for c in t) / max(1, len(t))) > 0.3
    url = df.url.fillna("").str.replace(r"^https?://(www\\.)?", "", regex=True).str.rstrip("/")
    prev = df.assign(u=url).groupby("u").created.shift()
    repost = (url != "") & (df.created - prev < 30 * 86400)
    reasons = {"spam-like submitter": spam_author, "domain never viral": dead_domain, "title under 3 words": short,
               "mostly non-Latin title": non_latin, "URL reposted within 30 days": repost}
    if version == "v3":
        start = df.loc[fit, "time"].max() - pd.Timedelta(days=365)
        reasons["older than 12 months"] = df.time < start
    if version == "v4":  # v2 + what Claude Haiku calls spam / self-promotion / off-topic
        rate = pd.read_parquet(DATA / "llm_rate.parquet").set_index("id").llm_score
        reasons["LLM: spam or off-topic"] = df.id.map(rate).eq(0)
    drop = fit & np.logical_or.reduce([r.to_numpy() for r in reasons.values()])
    counts = {k: int((fit & r).sum()) for k, r in reasons.items()}
    return pd.Series(drop, index=df.index), counts
