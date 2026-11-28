"""Download Hacker News stories (Algolia API) from 2025-01-01 to 2026-11-20, one six-hour window per request.

num_comments is stored for analysis only: it is known after the fact and must never be a feature.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

URL = "https://hn.algolia.com/api/v1/search_by_date"
START, END = pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2026-11-20", tz="UTC")
OUT = Path(__file__).parent / "data" / "stories.parquet"
FIELDS = ["objectID", "title", "url", "points", "num_comments", "author", "created_at_i", "_tags"]
session = requests.Session()


def window(lo: int, hi: int) -> list[dict]:
    """Stories with lo <= created < hi. Algolia returns at most 1000 hits, so full windows are split."""
    params = {"tags": "story", "hitsPerPage": 1000, "attributesToRetrieve": ",".join(FIELDS),
              "attributesToHighlight": "", "numericFilters": f"created_at_i>={lo},created_at_i<{hi}"}
    for attempt in range(6):
        r = session.get(URL, params=params, timeout=60)
        if r.status_code == 200:
            break
        time.sleep(2 ** attempt)
    r.raise_for_status()
    hits = r.json()["hits"]
    if len(hits) >= 1000:
        mid = (lo + hi) // 2
        return window(lo, mid) + window(mid, hi)
    return [{k: h.get(k) for k in FIELDS} for h in hits]


def main() -> None:
    if OUT.exists():
        print("already there")
        return
    OUT.parent.mkdir(exist_ok=True)
    edges = range(int(START.timestamp()), int(END.timestamp()), 6 * 3600)
    with ThreadPoolExecutor(4) as pool:
        rows = [r for part in pool.map(lambda lo: window(lo, lo + 6 * 3600), edges) for r in part]
    df = pd.DataFrame(rows).drop_duplicates("objectID").rename(columns={"objectID": "id", "created_at_i": "created"})
    df["_tags"] = df["_tags"].map(lambda t: ",".join(t))
    df["id"] = df["id"].astype(int)
    df.sort_values("created", ignore_index=True).to_parquet(OUT)
    print(f"{len(df):,} stories, {(df.points > 100).mean():.2%} above 100 points")


if __name__ == "__main__":
    main()
