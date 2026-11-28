"""HackerNews Intelligence API: posting-time prediction, live early signal, 14-day trends, search."""
from __future__ import annotations

import json
import logging
import sqlite3
import time

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hnintel.ml_logic.data import ROOT
from hnintel.ml_logic.registry import engine1, explain_words, features_for, predict_proba

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
app = FastAPI(title="HackerNews Intelligence")


class Post(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    url: str = ""
    author: str = ""


class Prediction(BaseModel):
    probability: float
    base_rate: float
    times_base_rate: float
    words_up: list[str]
    words_down: list[str]


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/predict", response_model=Prediction)
def predict(post: Post) -> Prediction:
    m = engine1()
    try:
        X = features_for(post.title, post.url, post.author)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    p = predict_proba(X)
    words = explain_words(m["title_meta_hist"], post.title)
    return Prediction(probability=p, base_rate=m["prior"], times_base_rate=p / m["prior"], words_up=words["up"], words_down=words["down"])


@app.get("/trends")
def trends() -> dict:
    d = ROOT / "reports" / "trends"
    if not (d / "rising_topics.csv").exists():
        raise HTTPException(status_code=404, detail="not_found")
    out = {"rising": pd.read_csv(d / "rising_topics.csv").head(15).to_dict("records")}
    if (d / "answers.json").exists():
        a = json.loads((d / "answers.json").read_text())
        out["recaps"] = [{"question": r["question"], "answer": r.get("answer_clean", r.get("answer")), "check": r.get("check")} for r in a["results"]]
        out["summary"] = a["summary"]
    return out


@app.get("/live")
def live(limit: int = 30) -> list[dict]:
    db = sqlite3.connect(ROOT / "data" / "live.sqlite")
    q = """SELECT s.id, s.title, s.url, s.time, n.score, n.comments, n.polled_at FROM stories s
           JOIN snapshots n ON n.id = s.id
           WHERE n.polled_at = (SELECT MAX(polled_at) FROM snapshots WHERE id = s.id) AND s.time > ?"""
    d = pd.read_sql(q, db, params=(int(time.time()) - 6 * 3600,))
    if d.empty:
        return []
    d["age_min"] = (d.polled_at - d.time) / 60
    d["velocity"] = d.score / d.age_min.clip(lower=1)
    model = ROOT / "models" / "live_60.joblib"
    if model.exists():
        import joblib
        m = joblib.load(model)
        t = pd.to_datetime(d.time, unit="s", utc=True)
        hour = t.dt.hour + t.dt.minute / 60
        X = pd.DataFrame({"log_points": np.log1p(d.score), "log_comments": np.log1p(d.comments), "velocity": d.velocity,
                          "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24)})
        d["probability"] = m["model"].predict_proba(m["scaler"].transform(X[m["features"]]))[:, 1]
    return d.sort_values("probability" if "probability" in d else "velocity", ascending=False).head(limit).to_dict("records")
