"""Engine 1: will a post pass 100 points? Trained on Jan 2025 - Aug 2026, tuned on Sep - Oct, scored once on the last 4 weeks.

    uv run python -m hnintel.train            # writes reports/engine1_v1.json and models/engine1.joblib (the served model)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hnintel.ml_logic.data import DATA, ROOT, day, load, unhealthy
from hnintel.ml_logic.features import EVENT, HISTORY, META, QUEUE, TOPIC, assert_no_leak, events, history, metadata, queue, topics
from hnintel.ml_logic.model import MetaLogit, TextLogit, bootstrap_diff, dummy, gbm_fit, rank, rank_fit, scores

log = logging.getLogger("train")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-embeddings", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    t_start = time.perf_counter()
    df = load()
    prior = df.loc[df.split == "train", "viral"].mean()
    X = pd.concat([metadata(df), history(df, prior), queue(df)], axis=1)
    assert_no_leak(list(X.columns))
    df = pd.concat([df, X], axis=1)
    if os.getenv("FEATURE_LLM") == "1":  # Claude Haiku's 0-5 title score as a feature (-1 = not rated)
        rate = pd.read_parquet(DATA / "llm_rate.parquet").set_index("id").llm_score
        df["llm_score"] = df.id.map(rate).fillna(-1).to_numpy()
    version = os.getenv("DATA_VERSION", "v1")
    data_info = {"version": version}
    if version != "v1":  # healthier training data; features (history) still come from all posts, the test split is untouched
        drop, counts = unhealthy(df, version)
        data_info |= {"dropped": int(drop.sum()), "by_reason": counts}
        df.loc[drop, "split"] = "dropped"
        log.info("data %s: %d training examples left out %s", version, int(drop.sum()), counts)
    emb = None
    if not args.no_embeddings and (DATA / "minilm.npy").exists():
        emb = np.load(DATA / "minilm.npy", mmap_mode="r")
        assert len(emb) == len(pd.read_parquet(DATA / "stories.parquet", columns=["id"])), "embeddings out of date"
        order = pd.read_parquet(DATA / "stories.parquet", columns=["id"]).id.to_numpy()
        pos = pd.Series(np.arange(len(order)), index=order)
        emb_rows = pos.loc[df.id.to_numpy()].to_numpy()
    if os.getenv("FEATURE_TOPIC") == "1":  # rising topics (needs the embeddings; topics fitted on training stories only)
        T = topics(df, emb[emb_rows] if emb is not None else None, (df.split == "train").to_numpy())
        df[TOPIC] = T.to_numpy()
    if os.getenv("FEATURE_EVENT") == "1":  # same-event crowding (earlier stories only; viral labels only when settled)
        df[EVENT] = events(df, emb[emb_rows]).to_numpy()
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    (ROOT / "reports").mkdir(exist_ok=True)
    log.info("rows: train %d, val %d, test %d; viral rate %.4f / %.4f / %.4f", tr.sum(), va.sum(), te.sum(),
             df.viral[tr].mean(), df.viral[va].mean(), df.viral[te].mean())

    def fit_all(fit, other):
        """Fit every model on `fit`, predict `other`. Returns predictions and the fitted models."""
        y = df.viral[fit].to_numpy()
        p, models = {}, {}
        p["dummy: base rate"] = dummy(y, other.sum())
        models["meta"] = MetaLogit(META).fit(df[fit], y)
        p["metadata only (logistic)"] = models["meta"].predict(df[other])
        models["title"] = TextLogit(C=0.5).fit(df[fit], y)
        p["title only (TF-IDF logistic)"] = models["title"].predict(df[other])
        models["title_meta"] = TextLogit(C=0.5, num=META).fit(df[fit], y)
        p["title + metadata (team's model)"] = models["title_meta"].predict(df[other])
        models["title_meta_hist"] = TextLogit(C=0.5, num=META + HISTORY).fit(df[fit], y)
        p["+ author, domain, URL history"] = models["title_meta_hist"].predict(df[other])
        return p, models

    # tune the boosted model on val, then refit on train + val
    cols = META + HISTORY + QUEUE + (["llm_score"] if "llm_score" in df else []) + (TOPIC if "topic" in df else []) + (EVENT if "event_n_24h" in df else [])
    def mat(m):
        base = df.loc[m, cols].to_numpy(np.float32)
        return np.hstack([base, np.asarray(emb[emb_rows[m.to_numpy()]], dtype=np.float32)]) if emb is not None else base
    t0 = time.perf_counter()
    ref = json.loads(Path(os.environ["ROUNDS_FROM"]).read_text()) if os.getenv("ROUNDS_FROM") else None
    if ref:  # data-version runs: same model settings as v1 (rounds, blend weight), only the training data changes
        rounds, w, rounds_r, rounds_k = ref["gbm_rounds"], ref["blend_weight"], ref["gbm_regression_rounds"], ref["ranker_rounds"]
    else:
        g = gbm_fit(mat(tr), df.viral[tr], mat(va), df.viral[va])
        rounds = g.best_iteration or 3000
        p_val_gbm = g.predict(mat(va))
        p_val, _ = fit_all(tr, va)
        w = max(np.arange(0, 1.01, 0.1), key=lambda w: scores(df.viral[va].to_numpy(), w * rank(p_val_gbm) + (1 - w) * rank(p_val["+ author, domain, URL history"]), day(df[va]), df.points[va].to_numpy())["precision_at_10_per_day"])
    log.info("tuned: %d rounds, blend weight %.1f (%.0f s)", rounds, w, time.perf_counter() - t0)

    fit = tr | va
    p, models = fit_all(fit, te)
    t0 = time.perf_counter()
    g = gbm_fit(mat(fit), df.viral[fit], rounds=rounds)
    gbm_s = time.perf_counter() - t0
    name_gbm = "LightGBM: metadata + history" + (" + MiniLM title embedding" if emb is not None else "")
    p[name_gbm] = g.predict(mat(te))
    # regression on log(points): uses everything (a 90-point post is not a failure), serves the ranking metrics
    t0r = time.perf_counter()
    lp = np.log1p(df.points.to_numpy())
    if not ref:
        gr = gbm_fit(mat(tr), lp[tr.to_numpy()], mat(va), lp[va.to_numpy()], objective="regression", metric="l2")
        rounds_r = gr.best_iteration or 3000
    gr = gbm_fit(mat(fit), lp[fit.to_numpy()], rounds=rounds_r, objective="regression")
    name_reg = "LightGBM regression on log(points)" + (" + embeddings" if emb is not None else "")
    p[name_reg] = gr.predict(mat(te))
    log.info("regression: %d rounds (%.0f s)", rounds_r, time.perf_counter() - t0r)
    # ranking: one query per day, graded by points
    t0k = time.perf_counter()
    dtr, dva = day(df[tr]), day(df[va])
    if not ref:
        gk = rank_fit(mat(tr), df.points[tr].to_numpy(), dtr, mat(va), df.points[va].to_numpy(), dva)
        rounds_k = gk.best_iteration or 3000
    gk = rank_fit(mat(fit), df.points[fit].to_numpy(), day(df[fit]), rounds=rounds_k)
    name_rank = "LightGBM lambdarank per day" + (" + embeddings" if emb is not None else "")
    p[name_rank] = gk.predict(mat(te))
    p["blend (classifier + regression + ranker)"] = (rank(p[name_gbm]) + rank(p[name_reg]) + rank(p[name_rank])) / 3
    log.info("ranker: %d rounds (%.0f s)", rounds_k, time.perf_counter() - t0k)
    p["blend (LightGBM + TF-IDF logistic)"] = w * rank(p[name_gbm]) + (1 - w) * rank(p["+ author, domain, URL history"])
    y, d, pts = df.viral[te].to_numpy(), day(df[te]), df.points[te].to_numpy()
    table = {k: scores(y, v, d, pts) for k, v in p.items()}
    best = max(table, key=lambda k: table[k]["precision_at_10_per_day"])
    pd.DataFrame({"id": df.id[te].to_numpy(), "time": df.time[te].to_numpy(), "points": pts, "viral": y, **p}).to_parquet(ROOT / "reports" / f"engine1_test_predictions_{version}{'_llmfeat' if 'llm_score' in df else ''}{'_topic' if 'topic' in df else ''}{'_event' if 'event_n_24h' in df else ''}.parquet")
    rng = np.random.default_rng(42)
    shuffled = gbm_fit(mat(fit), rng.permutation(df.viral[fit].to_numpy()), rounds=min(rounds, 300)).predict(mat(te))
    out = {"scored_at": datetime.now(timezone.utc).isoformat(), "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
           "test_window": [str(df.time[te].min()), str(df.time[te].max())], "viral_rate_test": float(y.mean()),
           "features": {"meta": META, "history": HISTORY, "queue": QUEUE, "embeddings": emb is not None}, "gbm_rounds": rounds, "blend_weight": float(w),
           "gbm_fit_seconds": gbm_s, "test": table, "best": best,
           "diff_vs_team_model_ci95": {k: bootstrap_diff(y, p["title + metadata (team's model)"], v, d) for k, v in p.items() if k != "title + metadata (team's model)"},
           "shuffled_target": scores(y, shuffled, d, pts), "gbm_regression_rounds": rounds_r, "ranker_rounds": rounds_k, "importance": dict(sorted(zip(cols, g.feature_importance("gain")[:len(cols)].round(0).tolist()), key=lambda kv: -kv[1])[:15]),
           "peak_ram_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, "total_seconds": time.perf_counter() - t_start}
    out["data"] = data_info | {"settings_from": os.getenv("ROUNDS_FROM")}
    tag = version + ("_llmfeat" if "llm_score" in df else "") + ("_topic" if "topic" in df else "") + ("_event" if "event_n_24h" in df else "")
    (ROOT / "reports" / f"engine1_{tag}.json").write_text(json.dumps(out, indent=2))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"title_meta_hist": models["title_meta_hist"], "gbm": g, "gbm_regression": gr, "ranker": gk, "blend_weight": w, "cols": cols, "prior": prior,
                 "embeddings": emb is not None, "queue_defaults": df.loc[fit, QUEUE].median().to_dict()},  # serving: queue unknown → median
                ROOT / "models" / ("engine1.joblib" if tag == "v1" else f"engine1_{tag}.joblib"))
    print(pd.DataFrame(table).T.round(4).to_string())
    print(json.dumps({k: v for k, v in out.items() if k not in ("test",)}, indent=1))


if __name__ == "__main__":
    main()
