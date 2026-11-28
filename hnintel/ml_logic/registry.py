"""Load the trained artifacts and the history lookups the posting-time model needs at prediction time."""
from __future__ import annotations

import time
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from hnintel.ml_logic.data import DATA, ROOT, load
from hnintel.ml_logic.features import PRIOR_K, SETTLE, metadata


@lru_cache
def engine1():
    return joblib.load(ROOT / "models" / "engine1.joblib")


@lru_cache
def lookups() -> dict:
    """Author, domain and URL history from settled posts (older than SETTLE), cached to models/history.joblib."""
    path = ROOT / "models" / "history.joblib"
    if path.exists():
        return joblib.load(path)
    df = load()
    df = df[df.created < time.time() - SETTLE]
    url = df.url.fillna("").str.replace(r"^https?://(www\.)?", "", regex=True).str.rstrip("/")
    out = {"prior": float(df.viral.mean()),
           "author": df.groupby("author").viral.agg(["size", "sum"]).to_dict("index"),
           "domain": df.groupby("domain").viral.agg(["size", "sum"]).to_dict("index"),
           "url_seen": url[url != ""].value_counts().to_dict(),
           "url_best": df.assign(u=url)[url != ""].groupby("u").points.max().to_dict()}
    joblib.dump(out, path)
    return out


def features_for(title: str, url: str = "", author: str = "", when: pd.Timestamp | None = None) -> pd.DataFrame:
    when = when or pd.Timestamp.now(tz="UTC")
    domain = pd.Series([url or ""]).str.extract(r"^https?://(?:www\.)?([^/:?#]+)", expand=False).fillna("").str.lower()[0]
    row = pd.DataFrame({"title": [title], "url": [url or None], "domain": [domain], "author": [author], "time": [when]})
    X = metadata(row)
    L = lookups()
    prior = L["prior"]
    a = L["author"].get(author, {"size": 0, "sum": 0})
    d = L["domain"].get(domain, {"size": 0, "sum": 0}) if domain else {"size": 0, "sum": 0}
    u = (url or "").split("://")[-1].removeprefix("www.").rstrip("/")
    X["author_n"], X["author_rate"], X["author_any"] = np.log1p(a["size"]), (a["sum"] + PRIOR_K * prior) / (a["size"] + PRIOR_K), int(a["sum"] > 0)
    X["domain_n"], X["domain_rate"] = np.log1p(d["size"]), (d["sum"] + 4 * PRIOR_K * prior) / (d["size"] + 4 * PRIOR_K)
    X["url_seen"], X["url_best"] = np.log1p(L["url_seen"].get(u, 0)) if u else 0, np.log1p(L["url_best"].get(u, 0)) if u else 0
    return pd.concat([row, X], axis=1)


def explain_words(model, title: str, k: int = 5) -> dict:
    """Words of the title that push the TF-IDF logistic model up or down (word features only)."""
    w = model.w
    x = w.transform([title])
    coef = model.m.coef_[0][: len(w.vocabulary_)]
    contrib = {f: float(x[0, i] * coef[i]) for f, i in w.vocabulary_.items() if x[0, i] != 0}
    s = sorted(contrib.items(), key=lambda kv: kv[1])
    return {"up": [w for w, v in s[::-1][:k] if v > 0], "down": [w for w, v in s[:k] if v < 0]}


@lru_cache
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def predict_proba(X: pd.DataFrame) -> float:
    """LightGBM on metadata + history + the title's MiniLM embedding (the best calibrated model, Brier 0.0391)."""
    m = engine1()
    X = X.copy()
    for c, v in m.get("queue_defaults", {}).items():  # how busy the queue is: unknown for a single request, training median
        if c not in X:
            X[c] = v
    base = X[m["cols"]].to_numpy(np.float32)
    if m["embeddings"]:
        e = encoder().encode(X.title.tolist(), normalize_embeddings=True).astype(np.float32)
        base = np.hstack([base, e])
    p = float(m["gbm"].predict(base)[0])
    return float(m["calibrator"].predict([p])[0]) if "calibrator" in m else p  # isotonic map fitted on the validation weeks
