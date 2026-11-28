"""Posting-time features: only what is known the moment a story is submitted.

History features (author, domain, URL) count only posts settled at least SETTLE days earlier, so their points are final.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

SETTLE = 3 * 86400
PRIOR_K = 5
FLAGS = {
    "politics": r"\b(?:trump|musk|china|chinese|elon|biden|putin|israel|gaza|ukraine|russia|election)\b",
    "death": r"\b(?:died|dies|has died|rip|obituary|passed away)\b",
    "ai": r"\b(?:ai|llm|llms|gpt|claude|gemini|openai|anthropic|chatgpt|agent|agents)\b",
    "release": r"\b(?:released?|launch(?:es|ed)?|announc(?:es|ed|ing)|introducing|v\d+(?:\.\d+)*)\b",
    "old": r"\((?:19|20)\d\d\)",
    "pdf": r"\[pdf\]|\.pdf\b",
    "question": r"\?$",
    "number": r"\d",
}
META = ["hour_sin", "hour_cos", "weekday", "chars", "words", "caps", "has_url", "show", "ask", "launch", "tell",
        *[f"kw_{k}" for k in FLAGS]]
HISTORY = ["author_n", "author_rate", "author_any", "domain_n", "domain_rate", "url_seen", "url_best"]
QUEUE = ["queue_1h", "queue_6h", "domain_today", "url_today", "author_today"]


def metadata(df: pd.DataFrame) -> pd.DataFrame:
    t = df.time
    hour = t.dt.hour + t.dt.minute / 60
    title = df.title.fillna("")
    low = title.str.lower()
    out = pd.DataFrame(index=df.index)
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["weekday"] = t.dt.day_of_week
    out["chars"], out["words"] = title.str.len(), title.str.split().str.len()
    out["caps"] = title.map(lambda s: sum(c.isupper() for c in s) / max(1, len(s)))
    out["has_url"] = (df.domain != "").astype(int)
    for k, p in (("show", "show hn"), ("ask", "ask hn"), ("launch", "launch hn"), ("tell", "tell hn")):
        out[k] = low.str.startswith(p).astype(int)
    for k, p in FLAGS.items():
        out[f"kw_{k}"] = low.str.contains(p, regex=True).astype(int)
    return out


def _history(df: pd.DataFrame, key: str, prior: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: settled earlier posts with the same key, how many went viral, best points among them."""
    n, v, best = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df))
    t, y, pts = df.created.to_numpy(), df.viral.to_numpy(), df.points.to_numpy()
    for k, idx in df.groupby(key, sort=False).indices.items():
        if k == "" or len(idx) < 2:
            continue
        ts = t[idx]
        k_settled = np.searchsorted(ts, ts - SETTLE, side="right")
        n[idx] = k_settled
        v[idx] = np.concatenate([[0], np.cumsum(y[idx])])[k_settled]
        best[idx] = np.concatenate([[0], np.maximum.accumulate(pts[idx])])[k_settled]
    return n, v, best


def history(df: pd.DataFrame, prior: float) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    n, v, _ = _history(df, "author", prior)
    out["author_n"], out["author_rate"], out["author_any"] = np.log1p(n), (v + PRIOR_K * prior) / (n + PRIOR_K), (v > 0).astype(int)
    n, v, _ = _history(df, "domain", prior)
    out["domain_n"], out["domain_rate"] = np.log1p(n), (v + 4 * PRIOR_K * prior) / (n + 4 * PRIOR_K)
    url = df.url.fillna("").str.replace(r"^https?://(www\.)?", "", regex=True).str.rstrip("/")
    # any earlier post of the same URL is known at posting time; its final points only once settled
    seen = df.assign(u=url).groupby("u").cumcount().to_numpy()
    out["url_seen"] = np.where(url == "", 0, np.log1p(seen))
    _, _, best = _history(df.assign(u=url), "u", prior)
    out["url_best"] = np.log1p(best)
    return out


def queue(df: pd.DataFrame) -> pd.DataFrame:
    """Competition at posting time: how many stories were submitted just before (all earlier, so known when posting)."""
    t = df.created.to_numpy()
    out = pd.DataFrame(index=df.index)
    for name, w in (("queue_1h", 3600), ("queue_6h", 6 * 3600)):
        out[name] = np.log1p(np.arange(len(t)) - np.searchsorted(t, t - w, side="left"))
    day = df.time.dt.floor("D")
    url = df.url.fillna("").str.replace(r"^https?://(www\.)?", "", regex=True).str.rstrip("/")
    for name, key in (("domain_today", df.domain), ("url_today", url), ("author_today", df.author)):
        c = df.assign(k=key, d=day).groupby(["k", "d"]).cumcount()
        out[name] = np.where(key == "", 0, np.log1p(c))
    return out


TOPIC = ["topic", "topic_share_14d", "topic_rise", "topic_viral_14d"]


def topics(df: pd.DataFrame, emb: np.ndarray, fit_mask: np.ndarray, k: int = 40, seed: int = 42) -> pd.DataFrame:
    """Rising topics, known at posting time. Topics = k-means on the title embeddings, fitted on training stories only.
    For a story posted on day d, from earlier days only:
      topic_share_14d  its topic's share of all stories in days d-14 .. d-1
      topic_rise       log of that share over the share in days d-70 .. d-15 (rising > 0)
      topic_viral_14d  the topic's viral rate among stories of days d-17 .. d-4 (settled: points final after 3 days)
    """
    from sklearn.cluster import MiniBatchKMeans
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(fit_mask)
    sample = rng.choice(idx, min(len(idx), 150_000), replace=False)
    km = MiniBatchKMeans(k, random_state=seed, batch_size=8192, n_init=3).fit(np.asarray(emb[np.sort(sample)], dtype=np.float32))
    lab = np.concatenate([km.predict(np.asarray(emb[i:i + 100_000], dtype=np.float32)) for i in range(0, len(emb), 100_000)])
    day = (df.time.dt.floor("D") - df.time.dt.floor("D").min()).dt.days.to_numpy()
    D = day.max() + 1
    n = np.zeros((D + 1, k)); v = np.zeros((D + 1, k))
    np.add.at(n, (day, lab), 1)
    np.add.at(v, (day, lab), df.viral.to_numpy())
    cn, cv = np.vstack([np.zeros(k), n.cumsum(0)]), np.vstack([np.zeros(k), v.cumsum(0)])  # cn[d] = sum of days < d

    def window(c, a, b):  # sum over days a .. b-1, clipped at 0
        a, b = np.clip(a, 0, D), np.clip(b, 0, D)
        return c[b] - c[a]
    w14 = window(cn, day - 14, day)
    w56 = window(cn, day - 70, day - 14)
    s14 = w14[np.arange(len(df)), lab] / np.maximum(w14.sum(1), 1)
    s56 = w56[np.arange(len(df)), lab] / np.maximum(w56.sum(1), 1)
    vn = window(cn, day - 17, day - 3)[np.arange(len(df)), lab]
    vv = window(cv, day - 17, day - 3)[np.arange(len(df)), lab]
    prior = df.viral.to_numpy()[fit_mask].mean()
    return pd.DataFrame({"topic": lab.astype(float), "topic_share_14d": s14, "topic_rise": np.log((s14 + 1e-3) / (s56 + 1e-3)),
                         "topic_viral_14d": (vv + 20 * prior) / (vn + 20)}, index=df.index)


EVENT = ["event_max_sim_24h", "event_n_24h", "event_first", "event_n_3_30d", "event_viral_3_30d"]


def events(df: pd.DataFrame, emb: np.ndarray, sim: float = 0.7, block: int = 1000) -> pd.DataFrame:
    """Same-event crowding at posting time, from stories posted BEFORE each story only (df sorted by `created`).
    Near-duplicate = cosine of the MiniLM title embeddings >= `sim` (same news, another outlet or wording).
      event_max_sim_24h  similarity of the closest title in the previous 24 h
      event_n_24h        near-duplicates in the previous 24 h (log1p): the first submission gets the votes
      event_first        1 when there is none (first submission of the event)
      event_n_3_30d      near-duplicates 3-30 days before (log1p): "covered before"
      event_viral_3_30d  of those, how many went viral (log1p; settled posts only, >= 3 days old)
    """
    E = np.asarray(emb, dtype=np.float32)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    t = df.created.to_numpy().astype(np.int64)
    assert (np.diff(t) >= 0).all(), "df must be sorted by created"
    viral = df.viral.to_numpy()
    n, day = len(df), 86400
    mx, n24, n330, v330 = (np.zeros(n, np.float32) for _ in range(4))
    for a in range(0, n, block):
        b = min(n, a + block)
        Q, tq = E[a:b], t[a:b]
        lo = np.searchsorted(t, tq[0] - day, "left")
        S = Q @ E[lo:b].T
        tc = t[lo:b]
        ok = (tc[None, :] < tq[:, None]) & (tc[None, :] >= tq[:, None] - day)
        S = np.where(ok, S, -1.0)
        mx[a:b] = np.clip(S.max(1), 0, 1)
        n24[a:b] = (S >= sim).sum(1)
        lo2, hi2 = np.searchsorted(t, tq[0] - 30 * day, "left"), np.searchsorted(t, tq[-1] - 3 * day, "left")
        if hi2 > lo2:
            S2 = Q @ E[lo2:hi2].T
            tc2 = t[lo2:hi2]
            hit = (S2 >= sim) & (tc2[None, :] >= tq[:, None] - 30 * day) & (tc2[None, :] < tq[:, None] - 3 * day)
            n330[a:b] = hit.sum(1)
            v330[a:b] = (hit & (viral[lo2:hi2][None, :] == 1)).sum(1)
    return pd.DataFrame({"event_max_sim_24h": mx, "event_n_24h": np.log1p(n24), "event_first": (n24 == 0).astype(np.float32),
                         "event_n_3_30d": np.log1p(n330), "event_viral_3_30d": np.log1p(v330)}, index=df.index)


def assert_no_leak(cols: list[str]) -> None:
    from hnintel.ml_logic.data import AFTER_THE_FACT
    bad = AFTER_THE_FACT & set(cols)
    assert not bad, f"after-the-fact columns used as features: {bad}"


def clean_title(s: pd.Series) -> pd.Series:
    return s.fillna("").map(lambda x: re.sub(r"\s+", " ", x).strip())
