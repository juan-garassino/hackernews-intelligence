"""Engine 3: after 30 or 60 minutes, will a story pass 100 points? Uses the collector's snapshots (data/live.sqlite).

Label: final points from the Algolia items API once a story is 48 h old (cached in live.sqlite, table final); younger
stories use the highest score seen in their first 8 hours, marked provisional. Baseline: "points at age A >= k" with k
chosen on the earlier days. Model: logistic regression on points, comments, velocity and hour at age A. Split by time.

    uv run python -m hnintel.live --age 60      # writes reports/live.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from hnintel.collector import DB
from hnintel.ml_logic.data import ROOT, THRESHOLD

FEATURES = ["log_points", "log_comments", "velocity", "hour_sin", "hour_cos"]
log = logging.getLogger("live")


def finals(db: sqlite3.Connection) -> None:
    """Final points for stories at least 48 h old, from Algolia (one request per story, cached)."""
    db.execute("CREATE TABLE IF NOT EXISTS final (id INTEGER PRIMARY KEY, points INTEGER, fetched INTEGER)")
    todo = [i for (i,) in db.execute("SELECT id FROM stories WHERE time < ? AND id NOT IN (SELECT id FROM final)", (int(time.time()) - 48 * 3600,))]

    def get(i):
        try:
            r = requests.get(f"https://hn.algolia.com/api/v1/items/{i}", timeout=20)
            return (i, r.json().get("points") if r.ok else None, int(time.time()))
        except requests.RequestException:
            return (i, None, int(time.time()))
    with ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(get, todo) if r[1] is not None]
    db.executemany("INSERT OR REPLACE INTO final VALUES (?,?,?)", rows)
    db.commit()


def table(age: int) -> pd.DataFrame:
    db = sqlite3.connect(DB)
    finals(db)
    s = pd.read_sql("SELECT * FROM stories", db)
    snap = pd.read_sql("SELECT * FROM snapshots", db)
    fin = pd.read_sql("SELECT * FROM final", db) if db.execute("SELECT name FROM sqlite_master WHERE name='final'").fetchone() else pd.DataFrame(columns=["id", "points"])
    snap = snap.merge(s[["id", "time"]], on="id")
    snap["age"] = (snap.polled_at - snap.time) / 60
    first = snap.groupby("id").age.min()
    seen_young = first[first <= age].index  # we saw it before it was `age` minutes old
    near = snap[(snap.age - age).abs() <= 6].copy()
    near["gap"] = (near.age - age).abs()
    at = near.sort_values("gap").groupby("id").first()
    best8 = snap[snap.age <= 8 * 60].groupby("id").score.max()
    d = s.set_index("id").join(at[["score", "comments", "age"]], how="inner").loc[lambda x: x.index.isin(seen_young)]
    d = d.join(fin.set_index("id").points.rename("final")).join(best8.rename("best8"))
    oldest = snap.groupby("id").age.max()
    d["provisional"] = d.final.isna()
    d = d[d.final.notna() | (oldest.reindex(d.index) >= 8 * 60 - 10)]  # needs a final score or 8 h of history
    d["points_end"] = d.final.fillna(d.best8)
    d["viral"] = (d.points_end > THRESHOLD).astype(int)
    t = pd.to_datetime(d.time, unit="s", utc=True)
    hour = t.dt.hour + t.dt.minute / 60
    d["log_points"], d["log_comments"] = np.log1p(d.score), np.log1p(d.comments)
    d["velocity"] = d.score / d.age.clip(lower=1)
    d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    d["day"] = t.dt.floor("D")
    return d.sort_values("time")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--age", type=int, default=60, help="minutes after posting")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    d = table(a.age)
    out = {"age_min": a.age, "stories": len(d), "viral": int(d.viral.sum()), "provisional_labels": int(d.provisional.sum()),
           "first": str(pd.to_datetime(d.time.min(), unit="s")) if len(d) else None, "last": str(pd.to_datetime(d.time.max(), unit="s")) if len(d) else None}
    if d.viral.sum() < 30:
        out["status"] = f"not enough data yet: {int(d.viral.sum())} viral stories (need 30); the collector keeps running"
    else:
        cut = d.time.quantile(0.7)
        tr, te = d[d.time <= cut], d[d.time > cut]
        k = max(range(1, 60), key=lambda k: _f1(tr.viral, tr.score >= k))  # the rule's threshold, chosen on the earlier days
        s = StandardScaler().fit(tr[FEATURES])
        m = LogisticRegression(max_iter=2000).fit(s.transform(tr[FEATURES]), tr.viral)
        p = m.predict_proba(s.transform(te[FEATURES]))[:, 1]
        out |= {"train": len(tr), "test": len(te), "test_viral": int(te.viral.sum()), "rule_k": k,
                "rule": {"pr_auc": float(average_precision_score(te.viral, te.score)), "roc_auc": float(roc_auc_score(te.viral, te.score)), "f1": _f1(te.viral, te.score >= k)},
                "model": {"pr_auc": float(average_precision_score(te.viral, p)), "roc_auc": float(roc_auc_score(te.viral, p)), "f1": _f1(te.viral, p >= 0.5)},
                "coefficients": dict(zip(FEATURES, m.coef_[0].round(3).tolist()))}
        import joblib
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump({"scaler": s, "model": m, "features": FEATURES, "age": a.age}, ROOT / "models" / f"live_{a.age}.joblib")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"live_{a.age}.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=1, default=str))


def _f1(y, flag) -> float:
    y, flag = np.asarray(y).astype(bool), np.asarray(flag).astype(bool)
    tp = (y & flag).sum()
    return float(2 * tp / max(1, y.sum() + flag.sum()))


if __name__ == "__main__":
    main()
