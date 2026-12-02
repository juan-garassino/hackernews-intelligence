"""Baselines, then logistic regression vs LightGBM on the SAME data and the SAME features, block by block.

Same split as hnintel.train (train → val for LightGBM's rounds → refit on train + val → test once). At every step both
models get exactly the same columns, so the difference is the model, not the features:
  metadata (time, length, capitals, Show/Ask/Launch HN, keyword flags)
  + context (author / domain / URL history, settled ≥ 3 days; the queue of the last hours)
  + title as a MiniLM embedding (384 numbers)
TF-IDF on the title is shown for the logistic regression only (200k sparse columns are not a LightGBM input).
Transfer (text): DistilBERT fine-tuned on the titles (hnintel.gpu_text, data/text_scores.parquet), alone and blended
50/50 by rank with the best LightGBM (weight fixed in advance).
Baselines: the constant "most frequent" prediction, a random ranking, and two shortcuts (Show/Ask/Launch HN alone,
the domain's past viral rate alone).

    uv run python -m hnintel.same_data        → reports/same_data.{json,md}
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hnintel.ml_logic.data import DATA, ROOT, day, load
from hnintel.ml_logic.features import HISTORY, META, QUEUE, assert_no_leak, history, metadata, queue
from hnintel.ml_logic.model import TextLogit, bootstrap_diff, gbm_fit, rank, scores

log = logging.getLogger("same_data")
BLOCKS = {"metadata": META, "metadata + context": META + HISTORY + QUEUE}


def logit(Xf, yf, Xo):
    s = StandardScaler().fit(Xf)
    return LogisticRegression(C=1.0, max_iter=3000).fit(s.transform(Xf), yf).predict_proba(s.transform(Xo))[:, 1]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = load()
    prior = df.loc[df.split == "train", "viral"].mean()
    X = pd.concat([metadata(df), history(df, prior), queue(df)], axis=1)
    assert_no_leak(list(X.columns))
    df = pd.concat([df, X], axis=1)
    order = pd.read_parquet(DATA / "stories.parquet", columns=["id"]).id.to_numpy()
    emb = np.load(DATA / "minilm.npy", mmap_mode="r")
    rows = pd.Series(np.arange(len(order)), index=order).loc[df.id.to_numpy()].to_numpy()
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    fit = tr | va
    y, d, pts = df.viral[te].to_numpy(), day(df[te]), df.points[te].to_numpy()
    log.info("train %d, val %d, test %d, viral %.3f", tr.sum(), va.sum(), te.sum(), y.mean())

    p = {"baseline: most frequent (never viral)": np.zeros(te.sum()),
         "baseline: random ranking": np.random.default_rng(42).random(te.sum()),
         "shortcut: Show / Ask / Launch HN only (logistic)": logit(df.loc[fit, ["show", "ask", "launch", "tell"]], df.viral[fit], df.loc[te, ["show", "ask", "launch", "tell"]]),
         "shortcut: the domain's past viral rate only": df.domain_rate[te].to_numpy()}

    def mat(m, cols, with_emb):
        base = df.loc[m, cols].to_numpy(np.float32)
        return np.hstack([base, np.asarray(emb[rows[m.to_numpy()]], dtype=np.float32)]) if with_emb else base

    pairs = []
    for name, cols in BLOCKS.items():
        for with_emb in (False, True):
            label = name + (" + title (MiniLM)" if with_emb else "")
            log.info("block: %s", label)
            p[f"logistic | {label}"] = logit(mat(fit, cols, with_emb), df.viral[fit], mat(te, cols, with_emb))
            g = gbm_fit(mat(tr, cols, with_emb), df.viral[tr], mat(va, cols, with_emb), df.viral[va])
            p[f"LightGBM | {label}"] = gbm_fit(mat(fit, cols, with_emb), df.viral[fit], rounds=g.best_iteration or 3000).predict(mat(te, cols, with_emb))
            pairs.append((f"LightGBM | {label}", f"logistic | {label}"))
    p["logistic | metadata + context + title (TF-IDF)"] = TextLogit(C=0.5, num=META + HISTORY + QUEUE).fit(df[fit], df.viral[fit]).predict(df[te])
    text = pd.read_parquet(DATA / "text_scores.parquet").set_index("id").text_score
    t = df.id[te].map(text)
    log.info("DistilBERT scores for %.1f%% of test stories", 100 * t.notna().mean())
    p["DistilBERT fine-tuned | title only"] = t.fillna(t.min()).to_numpy()
    best = "LightGBM | metadata + context + title (MiniLM)"
    p["blend 50/50 | LightGBM (everything) + DistilBERT"] = 0.5 * rank(p[best]) + 0.5 * rank(p["DistilBERT fine-tuned | title only"])
    pd.DataFrame({"id": df.id[te].to_numpy(), **p}).to_parquet(ROOT / "reports" / "same_data_test_predictions.parquet")

    table = {k: scores(y, v, d, pts) for k, v in p.items()}
    paired = {f"{a} vs {b}": bootstrap_diff(y, p[b], p[a], d) for a, b in pairs}
    out = {"rows": {"fit": int(fit.sum()), "test": int(te.sum())}, "viral_rate_test": float(y.mean()), "test": table,
           "pr_auc_diff_ci95_lightgbm_minus_logistic": paired}
    (ROOT / "reports" / "same_data.json").write_text(json.dumps(out, indent=1))
    md = ["# Baselines, then logistic regression vs LightGBM: same data, same features", "",
          f"Test: {te.sum():,} stories, {100 * y.mean():.1f}% viral. Trained on {fit.sum():,} earlier stories.", "",
          "| model | precision@10 per day | lift | PR-AUC | daily Spearman |", "|---|---|---|---|---|"]
    for k, r in table.items():
        md.append(f"| {k} | {r['precision_at_10_per_day']:.3f} | {r['lift_at_10']:.1f}× | {r['pr_auc']:.3f} | {r['spearman_daily']:.3f} |")
    md += ["", "LightGBM − logistic, same features (PR-AUC, 95% interval over resampled days):", ""]
    md += [f"- {k}: [{v[0]:+.3f}, {v[1]:+.3f}]" for k, v in paired.items()]
    (ROOT / "reports" / "same_data.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
