"""Engine 1 models, from the dummy to the blend. Every model sees only posting-time information."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 42


def scores(y: np.ndarray, p: np.ndarray, days: np.ndarray, points: np.ndarray | None = None) -> dict:
    """Main: precision@10 per day and its lift over the day's base rate; daily Spearman with the real points.
    Also: recall@30 per day, PR-AUC (technical check), Brier skill score (only for probabilities)."""
    from scipy.stats import spearmanr
    d = pd.DataFrame({"y": y, "p": p, "d": days, "pts": points if points is not None else y})
    top = d.sort_values("p", ascending=False).groupby("d")
    at10 = top.head(10).groupby("d").y.mean().mean()
    rec30 = (top.head(30).groupby("d").y.sum() / d.groupby("d").y.sum().clip(lower=1)).mean()
    base = d.groupby("d").y.mean().mean()
    sp = d.groupby("d").apply(lambda g: spearmanr(g.p, g.pts).statistic if g.p.nunique() > 1 else np.nan, include_groups=False).mean()
    out = {"precision_at_10_per_day": float(at10), "lift_at_10": float(at10 / base), "recall_at_30_per_day": float(rec30),
           "spearman_daily": float(sp), "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}
    if p.min() >= 0 and p.max() <= 1:
        bs, ref = brier_score_loss(y, p), brier_score_loss(y, np.full(len(y), y.mean()))
        out["brier_skill"] = float(1 - bs / ref)
    return out


def bootstrap_diff(y, a, b, days, n=1000) -> list[float]:
    """95% interval of PR-AUC (b - a), resampling whole days."""
    rng, groups = np.random.default_rng(SEED), list(pd.Series(range(len(y))).groupby(days).indices.values())
    out = []
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def dummy(y_fit, n):
    return DummyClassifier(strategy="prior").fit(np.zeros((len(y_fit), 1)), y_fit).predict_proba(np.zeros((n, 1)))[:, 1]


class TextLogit:
    """TF-IDF of the title (words and word pairs), optionally with standardised numeric features."""

    def __init__(self, C=1.0, num: list[str] | None = None):
        self.C, self.num = C, num or []

    def _x(self, df, fit=False):
        if fit:
            self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000, sublinear_tf=True, strip_accents="unicode")
            parts = [self.w.fit_transform(df.title)]
            if self.num:
                self.s = StandardScaler().fit(df[self.num])
        else:
            parts = [self.w.transform(df.title)]
        if self.num:
            parts.append(csr_matrix(self.s.transform(df[self.num])))
        return hstack(parts).tocsr()

    def fit(self, df, y):
        self.m = LogisticRegression(C=self.C, max_iter=3000, solver="liblinear").fit(self._x(df, fit=True), y)
        return self

    def predict(self, df):
        return self.m.predict_proba(self._x(df))[:, 1]


class MetaLogit:
    def __init__(self, cols, C=1.0):
        self.cols, self.C = cols, C

    def fit(self, df, y):
        self.s = StandardScaler().fit(df[self.cols])
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(self.s.transform(df[self.cols]), y)
        return self

    def predict(self, df):
        return self.m.predict_proba(self.s.transform(df[self.cols]))[:, 1]


def gbm_params(objective="binary", **p):
    return dict(objective=objective, learning_rate=0.03, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, seed=SEED, verbosity=-1, num_threads=4, **p)


def gbm_fit(X, y, Xv=None, yv=None, rounds=3000, **p):
    d = lgb.Dataset(X, y, free_raw_data=False)
    if Xv is None:
        return lgb.train(gbm_params(**p), d, rounds)
    metric = p.pop("metric", "average_precision")
    return lgb.train(gbm_params(metric=metric, **p), d, rounds, valid_sets=[lgb.Dataset(Xv, yv, reference=d)],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def rank(p: np.ndarray) -> np.ndarray:
    return pd.Series(p).rank(pct=True).to_numpy()


def relevance(points: np.ndarray) -> np.ndarray:
    """Graded labels for the ranker: <10, 10-49, 50-100, 101-300, >300 points."""
    return np.digitize(points, [10, 50, 101, 301]).astype(int)


def rank_fit(X, points, days, Xv=None, pv=None, dv=None, rounds=3000):
    """LightGBM lambdarank, one query per day: learns to order the day's posts, which is what precision@10 per day measures."""
    def groups(d):
        return pd.Series(d).groupby(d, sort=False).size().to_numpy()
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.03, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, seed=SEED, verbosity=-1, num_threads=4,
                  lambdarank_truncation_level=30, label_gain=[0, 1, 3, 7, 15])
    d = lgb.Dataset(X, relevance(points), group=groups(days), free_raw_data=False)
    if Xv is None:
        return lgb.train(params, d, rounds)
    v = lgb.Dataset(Xv, relevance(pv), group=groups(dv), reference=d)
    return lgb.train(params, d, rounds, valid_sets=[v], callbacks=[lgb.early_stopping(100, verbose=False)])
