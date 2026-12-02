"""XGBoost next to LightGBM on the same columns, then two new posting-time features of the kind that worked
(domain_rate: one honest history number beats many hand flags):

  points history   author / domain mean log(1 + points) over settled earlier posts (smoother than the viral rate:
                   a domain whose stories get 80 points is not the same as one whose stories get 2)
  title neighbours k-means on the MiniLM title embeddings (500 clusters, fitted on training stories), then the
                   cluster's viral rate and mean log points over settled earlier posts ("titles like this one")

Choices on validation (train → val), test once at the end (refit on train + val with the chosen rounds).

    PYTHONPATH=. uv run --with xgboost python -m hnintel.xgb_features   → reports/xgb_features.{json,md}
"""
from __future__ import annotations

import json
import logging
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score

from hnintel.ml_logic.data import DATA, ROOT, day, load
from hnintel.ml_logic.features import HISTORY, META, QUEUE, SETTLE, assert_no_leak, history, metadata, queue
from hnintel.ml_logic.model import bootstrap_diff, gbm_params, scores

log = logging.getLogger("xgb_features")
NEW_POINTS = ["author_logpts", "domain_logpts"]
NEW_TITLE = ["title_cluster_rate", "title_cluster_logpts", "title_cluster_n"]


def settled_mean(df: pd.DataFrame, key: pd.Series, val: np.ndarray, prior: float, k: float):
    """Per row: n settled earlier posts with the same key and the shrunk mean of `val` over them."""
    n, s = np.zeros(len(df)), np.zeros(len(df))
    t = df.created.to_numpy()
    for g, idx in pd.Series(np.arange(len(df))).groupby(key.to_numpy(), sort=False).indices.items():
        if g in ("", -1) or len(idx) < 2:
            continue
        cut = np.searchsorted(t[idx], t[idx] - SETTLE, side="right")
        n[idx], s[idx] = cut, np.concatenate([[0], np.cumsum(val[idx])])[cut]
    return n, (s + k * prior) / (n + k)


def new_features(df, emb, rows, fit_mask):
    lp = np.log1p(df.points.to_numpy().astype(float))
    prior_lp, prior_v = lp[fit_mask].mean(), df.viral[fit_mask].mean()
    out = pd.DataFrame(index=df.index)
    _, out["author_logpts"] = settled_mean(df, df.author.fillna(""), lp, prior_lp, 5)
    _, out["domain_logpts"] = settled_mean(df, df.domain.fillna(""), lp, prior_lp, 20)
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(np.flatnonzero(fit_mask), 150_000, replace=False))
    E = lambda i: np.asarray(emb[rows[i]], dtype=np.float32)  # noqa: E731
    km = MiniBatchKMeans(500, random_state=42, batch_size=8192, n_init=3).fit(E(sample))
    lab = pd.Series(np.concatenate([km.predict(E(np.arange(a, min(a + 100_000, len(df)))))
                                    for a in range(0, len(df), 100_000)]), index=df.index)
    n, out["title_cluster_rate"] = settled_mean(df, lab, df.viral.to_numpy().astype(float), prior_v, 20)
    _, out["title_cluster_logpts"] = settled_mean(df, lab, lp, prior_lp, 20)
    out["title_cluster_n"] = np.log1p(n)
    return out


def xgb_params():
    return dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", grow_policy="lossguide",
                max_leaves=63, max_depth=0, eta=0.03, subsample=0.8, colsample_bytree=0.5, min_child_weight=8,
                reg_lambda=10.0, seed=42, nthread=4)


def fit_lgb(Xtr, ytr, Xva, yva):
    m = lgb.train(gbm_params(metric="average_precision"), lgb.Dataset(Xtr, ytr), 3000,
                  valid_sets=[lgb.Dataset(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(Xva), m.best_iteration


def refit_lgb(X, y, rounds, Xte):
    return lgb.train(gbm_params(), lgb.Dataset(X, y), rounds).predict(Xte)


def fit_xgb(Xtr, ytr, Xva, yva):
    dva = xgb.DMatrix(Xva, yva)
    m = xgb.train(xgb_params(), xgb.DMatrix(Xtr, ytr), 3000, evals=[(dva, "val")], early_stopping_rounds=100, verbose_eval=False)
    return m.predict(dva, iteration_range=(0, m.best_iteration + 1)), m.best_iteration + 1


def refit_xgb(X, y, rounds, Xte):
    return xgb.train(xgb_params(), xgb.DMatrix(X, y), rounds).predict(xgb.DMatrix(Xte))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = load()
    prior = df.loc[df.split == "train", "viral"].mean()
    df = pd.concat([df, metadata(df), history(df, prior), queue(df)], axis=1)
    order = pd.read_parquet(DATA / "stories.parquet", columns=["id"]).id.to_numpy()
    emb = np.load(DATA / "minilm.npy", mmap_mode="r")
    rows = pd.Series(np.arange(len(order)), index=order).loc[df.id.to_numpy()].to_numpy()
    tr, va, te = ((df.split == s).to_numpy() for s in ("train", "val", "test"))
    t0 = time.time()
    df = pd.concat([df, new_features(df, emb, rows, tr)], axis=1)
    log.info("new features in %.0f s", time.time() - t0)
    base = META + HISTORY + QUEUE
    sets = {"base": base, "base + points history": base + NEW_POINTS, "base + title neighbours": base + NEW_TITLE,
            "base + both": base + NEW_POINTS + NEW_TITLE}
    for c in sets.values():
        assert_no_leak(c)

    def mat(m, cols):
        return np.hstack([df.loc[m, cols].to_numpy(np.float32), np.asarray(emb[rows[m]], dtype=np.float32)])

    yv, yt, dv, dt, pv, pt = (df.viral[va].to_numpy(), df.viral[te].to_numpy(), day(df[va]), day(df[te]),
                              df.points[va].to_numpy(), df.points[te].to_numpy())
    val, rounds = {}, {}
    for name, cols in sets.items():
        Xtr, Xva = mat(tr, cols), mat(va, cols)
        for algo, fit in (("LightGBM", fit_lgb), ("XGBoost", fit_xgb)):
            if algo == "XGBoost" and name not in ("base", "base + both"):
                continue
            t0 = time.time()
            p, r = fit(Xtr, df.viral[tr].to_numpy(), Xva, yv)
            key = f"{algo} | {name} + title (MiniLM)"
            val[key], rounds[key] = scores(yv, p, dv, pv), r
            log.info("%s: val PR-AUC %.4f P@10 %.3f, %d rounds, %.0f s", key, val[key]["pr_auc"],
                     val[key]["precision_at_10_per_day"], r, time.time() - t0)
    lgb_keys = [k for k in val if k.startswith("LightGBM")]
    best = max(lgb_keys, key=lambda k: val[k]["pr_auc"])
    log.info("chosen on validation: %s", best)

    fit = tr | va
    test, P = {}, {}
    finals = ["LightGBM | base + title (MiniLM)", "XGBoost | base + title (MiniLM)", best, "XGBoost | base + both + title (MiniLM)"]
    for key in dict.fromkeys(finals):
        algo, name = key.split(" | ")[0], key.split(" | ")[1].removesuffix(" + title (MiniLM)")
        cols = sets[name]
        refit = refit_lgb if algo == "LightGBM" else refit_xgb
        P[key] = refit(mat(fit, cols), df.viral[fit].to_numpy(), rounds[key], mat(te, cols))
        test[key] = scores(yt, P[key], dt, pt)
        log.info("TEST %s: PR-AUC %.4f P@10 %.3f", key, test[key]["pr_auc"], test[key]["precision_at_10_per_day"])
    ref = "LightGBM | base + title (MiniLM)"
    paired = {f"{k} − {ref}": bootstrap_diff(yt, P[ref], P[k], dt) for k in P if k != ref}
    out = {"chosen_on_validation": best, "rounds": rounds, "validation": val, "test": test, "test_pr_auc_diff_ci95": paired}
    (ROOT / "reports" / "xgb_features.json").write_text(json.dumps(out, indent=1))
    md = ["# XGBoost vs LightGBM, and two new features", "", "Validation (train → val; choices made here):", "",
          "| model | P@10/day | lift | PR-AUC | Spearman | rounds |", "|---|---|---|---|---|---|"]
    md += [f"| {k} | {v['precision_at_10_per_day']:.3f} | {v['lift_at_10']:.1f}× | {v['pr_auc']:.3f} | {v['spearman_daily']:.3f} | {rounds[k]} |" for k, v in val.items()]
    md += ["", f"Chosen on validation: **{best}**. Test (refit on train + val, scored once):", "",
           "| model | P@10/day | lift | PR-AUC | Spearman |", "|---|---|---|---|---|"]
    md += [f"| {k} | {v['precision_at_10_per_day']:.3f} | {v['lift_at_10']:.1f}× | {v['pr_auc']:.3f} | {v['spearman_daily']:.3f} |" for k, v in test.items()]
    md += ["", f"PR-AUC vs {ref}, 95% interval over resampled test days:", ""]
    md += [f"- {k}: [{a:+.3f}, {b:+.3f}]" for k, (a, b) in paired.items()]
    (ROOT / "reports" / "xgb_features.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
