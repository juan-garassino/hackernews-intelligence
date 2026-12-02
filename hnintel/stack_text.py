"""The DistilBERT title score as a feature, by stacking (it has honest scores only for val and test: it was trained
on the training stories).

  level 1 (trained on train only): LightGBM on metadata + context + title (MiniLM); DistilBERT on the title
  level 2 (trained on val only):   logistic regression on [logit(LightGBM), DistilBERT score]
  test, once:                      level 2 vs LightGBM alone vs the fixed 50/50 rank blend

    PYTHONPATH=. uv run python -m hnintel.stack_text   → reports/stack_text.{json,md}
"""
from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hnintel.ml_logic.data import DATA, ROOT, day, load
from hnintel.ml_logic.features import HISTORY, META, QUEUE, assert_no_leak, history, metadata, queue
from hnintel.ml_logic.model import bootstrap_diff, gbm_params, rank, scores

log = logging.getLogger("stack_text")
ROUNDS = 692  # LightGBM's early-stopping rounds on val for these columns (reports/xgb_features.json)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = load()
    prior = df.loc[df.split == "train", "viral"].mean()
    df = pd.concat([df, metadata(df), history(df, prior), queue(df)], axis=1)
    cols = META + HISTORY + QUEUE
    assert_no_leak(cols)
    order = pd.read_parquet(DATA / "stories.parquet", columns=["id"]).id.to_numpy()
    emb = np.load(DATA / "minilm.npy", mmap_mode="r")
    rows = pd.Series(np.arange(len(order)), index=order).loc[df.id.to_numpy()].to_numpy()
    tr, va, te = ((df.split == s).to_numpy() for s in ("train", "val", "test"))

    def mat(m):
        return np.hstack([df.loc[m, cols].to_numpy(np.float32), np.asarray(emb[rows[m]], dtype=np.float32)])

    gbm = lgb.train(gbm_params(), lgb.Dataset(mat(tr), df.viral[tr].to_numpy()), ROUNDS)
    text = pd.read_parquet(DATA / "text_scores.parquet").set_index("id").text_score
    Z = {}
    for name, m in (("val", va), ("test", te)):
        p = np.clip(gbm.predict(mat(m)), 1e-6, 1 - 1e-6)
        t = df.id[m].map(text)
        log.info("%s: DistilBERT score for %.1f%% of stories", name, 100 * t.notna().mean())
        Z[name] = np.c_[np.log(p / (1 - p)), t.fillna(t.min()).to_numpy()]
    s = StandardScaler().fit(Z["val"])
    stack = LogisticRegression(C=1.0).fit(s.transform(Z["val"]), df.viral[va])
    log.info("level-2 weights (standardised) LightGBM %.2f, DistilBERT %.2f", *stack.coef_[0])

    yt, dt, pt = df.viral[te].to_numpy(), day(df[te]), df.points[te].to_numpy()
    ref = pd.read_parquet(ROOT / "reports" / "same_data_test_predictions.parquet").set_index("id").loc[df.id[te]]
    P = {"LightGBM everything (train + val, the table's best)": ref["LightGBM | metadata + context + title (MiniLM)"].to_numpy(),
         "LightGBM everything (train only, level 1)": 1 / (1 + np.exp(-Z["test"][:, 0])),
         "blend 50/50 by rank (fixed)": ref["blend 50/50 | LightGBM (everything) + DistilBERT"].to_numpy(),
         "stacked: logistic on LightGBM + DistilBERT (fit on val)": stack.predict_proba(s.transform(Z["test"]))[:, 1]}
    test = {k: scores(yt, v, dt, pt) for k, v in P.items()}
    base = "LightGBM everything (train + val, the table's best)"
    paired = {f"{k} − {base}": bootstrap_diff(yt, P[base], P[k], dt) for k in P if k != base}
    out = {"level2_weights": dict(zip(["lightgbm_logit", "distilbert"], map(float, stack.coef_[0]))), "test": test,
           "test_pr_auc_diff_ci95": paired}
    (ROOT / "reports" / "stack_text.json").write_text(json.dumps(out, indent=1))
    md = ["# The DistilBERT title score as a feature (stacking)", "",
          f"Level 2 = logistic regression fitted on the {va.sum():,} validation stories; weights (standardised): "
          f"LightGBM {stack.coef_[0][0]:.2f}, DistilBERT {stack.coef_[0][1]:.2f}. Test, scored once:", "",
          "| model | P@10/day | lift | PR-AUC | Spearman |", "|---|---|---|---|---|"]
    md += [f"| {k} | {v['precision_at_10_per_day']:.3f} | {v['lift_at_10']:.1f}× | {v['pr_auc']:.3f} | {v['spearman_daily']:.3f} |" for k, v in test.items()]
    md += ["", "PR-AUC vs the table's best, 95% interval over resampled test days:", ""]
    md += [f"- {k}: [{a:+.3f}, {b:+.3f}]" for k, (a, b) in paired.items()]
    (ROOT / "reports" / "stack_text.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
