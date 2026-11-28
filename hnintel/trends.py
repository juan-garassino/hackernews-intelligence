"""Engine 2, the team's "14-day Trend RAG": what have viral posts been about in the last 14 days?

Retrieve: viral posts of the window, embedded (MiniLM); the question's nearest posts, spread over topic clusters.
Generate: an LLM on Groq (free tier) writes the recap and must cite post ids like [123456].
Check: every cited id must be one of the retrieved posts; share of sentences with a citation; relevance of the cited posts
to the question, against the same recap built from random viral posts of the window (the baseline).
Rising topics (no LLM): KMeans topics over 70 days, share in the last 14 days vs the 56 before (binomial z), viral rate.

    uv run python -m hnintel.trends --asof 2026-11-19            # rising topics + recaps for the fixed questions
    uv run python -m hnintel.trends --ask "what is new in Rust?"
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

from hnintel.ml_logic.data import DATA, ROOT, load

GROQ = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.getenv("HN_LLM_MODEL", "openai/gpt-oss-120b")
FALLBACK = "openai/gpt-oss-20b"
QUESTIONS = ["What are the main themes of the last two weeks?", "What is happening in AI and LLMs?",
             "What security incidents and privacy issues came up?", "What is new in programming languages and developer tools?",
             "What happened with big tech companies?", "What hardware and chips news was popular?",
             "What science and research stories went viral?", "What did people show and launch (Show HN, launches)?"]
SYSTEM = ("You summarise Hacker News for a reader. Use ONLY the posts given. Write 4 to 7 short bullet points, each one theme. "
          "End every bullet with the ids of the posts it is based on, in square brackets, like [41234567, 41234999]. "
          "Never cite an id that is not in the list. If the posts don't answer the question, say so.")
log = logging.getLogger("trends")
_encoder = None


def encode(texts: list[str]) -> np.ndarray:
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def window(df: pd.DataFrame, emb: np.ndarray, asof: pd.Timestamp, days: int = 14, before: int = 56):
    t = df.time
    recent = (t > asof - pd.Timedelta(days=days)) & (t <= asof)
    earlier = (t > asof - pd.Timedelta(days=days + before)) & (t <= asof - pd.Timedelta(days=days))
    return recent.to_numpy(), earlier.to_numpy()


def topics(df: pd.DataFrame, emb: np.ndarray, recent: np.ndarray, earlier: np.ndarray, ks=(20, 30, 40)) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """KMeans over all posts of both windows; k picked by stability (adjusted Rand between two seeds)."""
    idx = np.flatnonzero(recent | earlier)
    X = emb[idx]
    stab = {}
    for k in ks:
        a = KMeans(k, n_init=3, random_state=0).fit_predict(X)
        b = KMeans(k, n_init=3, random_state=1).fit_predict(X)
        stab[k] = float(adjusted_rand_score(a, b))
    k = max(stab, key=stab.get)
    lab = np.full(len(df), -1)
    lab[idx] = KMeans(k, n_init=5, random_state=0).fit_predict(X)
    docs = df.title.iloc[idx].groupby(lab[idx]).apply(" ".join)
    tf = TfidfVectorizer(stop_words="english", max_df=0.5, min_df=2, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.]{1,}\b")
    W = tf.fit_transform(docs)
    voc = np.array(tf.get_feature_names_out())
    rows = []
    n1, n0 = recent.sum(), earlier.sum()
    for c in range(k):
        r1, r0 = ((lab == c) & recent).sum(), ((lab == c) & earlier).sum()
        p1, p0 = r1 / n1, max(r0 / n0, 1e-4)
        viral_recent = df.viral.to_numpy()[(lab == c) & recent]
        rows.append({"topic": c, "keywords": " ".join(voc[np.asarray(W[c].todense()).ravel().argsort()[::-1][:6]]),
                     "posts_14d": int(r1), "share_14d": p1, "share_before": r0 / n0, "rising_z": (p1 - p0) / np.sqrt(p0 * (1 - p0) / n1),
                     "viral_rate_14d": float(viral_recent.mean()) if len(viral_recent) else 0.0, "viral_14d": int(viral_recent.sum())})
    return pd.DataFrame(rows).sort_values("rising_z", ascending=False), lab, {"k": k, "stability_ari": stab}


def retrieve(df, emb, recent, lab, question: str, k: int = 40, per_topic: int = 5) -> pd.DataFrame:
    viral = np.flatnonzero(recent & (df.viral.to_numpy() == 1))
    q = encode([question])[0]
    sim = emb[viral] @ q
    order = viral[np.argsort(-sim)]
    picked, count = [], {}
    for i in order:  # at most per_topic posts per topic, so one story can't fill the prompt
        if count.get(lab[i], 0) < per_topic:
            picked.append(i)
            count[lab[i]] = count.get(lab[i], 0) + 1
        if len(picked) == k:
            break
    out = df.iloc[picked][["id", "title", "points", "domain"]].copy()
    out["similarity"] = (emb[picked] @ q).round(3)
    return out


def ask_llm(question: str, posts: pd.DataFrame) -> tuple[str, str]:
    lines = "\n".join(f"[{r.id}] {r.title} ({r.points} points{', ' + r.domain if r.domain else ''})" for r in posts.itertuples())
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Question: {question}\n\nPosts:\n{lines}"}]
    for model in (MODEL, FALLBACK):
        for attempt in range(4):
            body = {"model": model, "messages": msgs, "temperature": 0.2, "max_tokens": 3000}
            if model.startswith("openai/gpt-oss"):
                body["reasoning_effort"] = "low"  # its hidden reasoning shares the token budget: keep it short
            r = requests.post(GROQ, headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, json=body, timeout=120)
            if r.status_code == 429:  # free tier: wait and retry
                time.sleep(float(r.headers.get("retry-after", 10)) + 1)
                continue
            if r.ok and (text := (r.json()["choices"][0]["message"].get("content") or "").strip()):
                return text, model
            log.warning("%s gave %s%s, retrying", model, r.status_code, " an empty answer" if r.ok else "")
            if r.ok:
                continue
            break
    raise RuntimeError(f"Groq failed: {r.status_code} {r.text[:200]}")


def normalise(answer: str) -> str:
    return answer.replace("【", "[").replace("】", "]")


def clean_citations(answer: str, allowed: set) -> str:
    """Keep only the ids that were in the retrieved posts (the model sometimes cites a near-miss of a real id)."""
    def fix(m):
        ok = [x for x in re.findall(r"\d{6,}", m.group(1)) if int(x) in allowed]
        return f"[{', '.join(ok)}]" if ok else ""
    return re.sub(r"\[([\d,\s]+)\]", fix, normalise(answer))


def check(answer: str, posts: pd.DataFrame, df: pd.DataFrame, emb: np.ndarray, question: str) -> dict:
    answer = normalise(answer)
    cited = [int(x) for x in re.findall(r"\d{6,}", " ".join(re.findall(r"\[([\d,\s]+)\]", answer)))]
    allowed = set(posts.id)
    bullets = [b for b in answer.splitlines() if b.strip().startswith(("-", "*", "•")) or re.match(r"^\s*\d+\.", b)]
    ok = [c for c in cited if c in allowed]
    pos = pd.Series(np.arange(len(df)), index=df.id)
    q = encode([question])[0]
    rel = float(np.mean(emb[pos.loc[ok].to_numpy()] @ q)) if ok else 0.0
    return {"cited": len(cited), "cited_valid": len(ok), "citation_precision": len(ok) / max(1, len(cited)),
            "bullets": len(bullets), "bullets_with_citation": sum(bool(re.search(r"\[\s*\d{6,}", b)) for b in bullets),
            "posts_used": len(set(ok)), "relevance_of_cited": rel}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asof", default="2026-11-19")
    ap.add_argument("--ask")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--recheck", action="store_true", help="recompute the checks on reports/trends/answers.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = load()
    emb = np.load(DATA / "minilm.npy", mmap_mode="r")
    assert len(emb) == len(pd.read_parquet(DATA / "stories.parquet", columns=["id"]))
    pos = pd.Series(np.arange(len(emb)), index=pd.read_parquet(DATA / "stories.parquet", columns=["id"]).id)
    emb = np.asarray(emb[pos.loc[df.id].to_numpy()])  # rows in df's order
    asof = pd.Timestamp(a.asof, tz="UTC") + pd.Timedelta(days=1)
    recent, earlier = window(df, emb, asof)
    table, lab, info = topics(df, emb, recent, earlier)
    out_dir = ROOT / "reports" / "trends"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "rising_topics.csv", index=False)
    print(table.head(12).round(3).to_string(index=False))
    if a.recheck:  # recompute the checks on the saved answers, no LLM call
        saved = json.loads((out_dir / "answers.json").read_text())
        for r in saved["results"]:
            posts = pd.DataFrame(r["retrieved"])
            rand = pd.DataFrame({"id": [int(x) for x in re.findall(r"\d{6,}", normalise(r["baseline_random_posts"]["answer"]))]})
            r["check"] = check(r["answer"], posts, df, emb, r["question"])
            r["answer_clean"] = clean_citations(r["answer"], set(posts.id))
            r["baseline_random_posts"]["check"]["relevance_of_cited"] = check(r["baseline_random_posts"]["answer"], rand, df, emb, r["question"])["relevance_of_cited"]
        results = saved["results"]
        summary = saved["summary"]
        for part in ("rag", "random"):
            cks = [r["check"] if part == "rag" else r["baseline_random_posts"]["check"] for r in results]
            summary[part] = {k: float(np.mean([c[k] for c in cks])) for k in cks[0] if k != "citation_precision"}
            answered = [c for c in cks if c["cited"]]
            summary[part]["citation_precision"] = float(np.mean([c["citation_precision"] for c in answered])) if answered else None
            summary[part]["citations_total"] = int(sum(c["cited"] for c in cks))
            summary[part]["citations_invalid"] = int(sum(c["cited"] - c["cited_valid"] for c in cks))
        (out_dir / "answers.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=int))
        print(json.dumps(summary, indent=1))
        return
    questions = [a.ask] if a.ask else QUESTIONS
    rng, results = np.random.default_rng(0), []
    viral_recent = np.flatnonzero(recent & (df.viral.to_numpy() == 1))
    for q in questions:
        posts = retrieve(df, emb, recent, lab, q)
        rand = df.iloc[rng.choice(viral_recent, len(posts), replace=False)][["id", "title", "points", "domain"]]
        row = {"question": q, "retrieved": posts.to_dict("records")}
        if not a.no_llm:
            ans, model = ask_llm(q, posts)
            ans_r, _ = ask_llm(q, rand)
            row |= {"model": model, "answer": ans, "answer_clean": clean_citations(ans, set(posts.id)), "check": check(ans, posts, df, emb, q),
                    "baseline_random_posts": {"answer": ans_r, "check": check(ans_r, rand, df, emb, q)}}
            log.info("%s → %s", q, row["check"])
        results.append(row)
    summary = {"asof": a.asof, "viral_posts_14d": int(len(viral_recent)), "posts_14d": int(recent.sum()), **info}
    if not a.no_llm:
        for part in ("rag", "random"):
            cks = [r["check"] if part == "rag" else r["baseline_random_posts"]["check"] for r in results]
            summary[part] = {k: float(np.mean([c[k] for c in cks])) for k in cks[0]}
            summary[part]["empty_answers"] = int(sum(c["cited"] == 0 and c["bullets"] == 0 for c in cks))
            answered = [c for c in cks if c["cited"]]
            summary[part]["citation_precision"] = float(np.mean([c["citation_precision"] for c in answered])) if answered else None
    (out_dir / ("answers.json" if not a.ask else "ask.json")).write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=int))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
