"""Training-data versions compared on the same test posts (last 4 settled weeks): v1 all posts, v2 junk left out,
v3 v2 + only the last 12 months, v4 v2 + posts Claude Haiku rated 0 (spam / off-topic) left out; `_llmfeat` adds
Haiku's 0-5 title score as a feature. Paired bootstrap over whole days, version minus v1, per model.
Also the DistilBERT title score (data/text_scores.parquet) blended 50/50 by rank with each version's best model:
the weight is fixed in advance, not tuned on the test.

    uv run python -m hnintel.compare
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from hnintel.ml_logic.data import DATA, ROOT, day
from hnintel.ml_logic.model import SEED, scores

RUNS = ["v1", "v2", "v3", "v4", "v1_llmfeat", "v4_llmfeat", "v1_topic", "v1_event"]
METRICS = ["precision_at_10_per_day", "lift_at_10", "spearman_daily", "pr_auc"]
GBM = "LightGBM: metadata + history + MiniLM title embedding"
KEEP = [GBM, "LightGBM regression on log(points) + embeddings", "title + metadata (team's model)", "blend: LightGBM + DistilBERT title (50/50 rank)"]


def paired(y, a, b, days, pts, metric, n=300) -> dict:
    rng, groups = np.random.default_rng(SEED), list(pd.Series(range(len(y))).groupby(days).indices.values())
    vals = []
    for _ in range(n):
        draw = rng.integers(0, len(groups), len(groups))
        i = np.concatenate([groups[j] for j in draw])
        d = np.repeat(np.arange(len(draw)), [len(groups[j]) for j in draw])  # a day drawn twice counts as two days
        vals.append(scores(y[i], b[i], d, pts[i])[metric] - scores(y[i], a[i], d, pts[i])[metric])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"diff": float(np.nanmean(vals)), "ci95": [float(lo), float(hi)], "beats": bool(lo > 0)}


def main() -> None:
    preds = {r: pd.read_parquet(f) for r in RUNS if (f := ROOT / "reports" / f"engine1_test_predictions_{r}.parquet").exists()}
    text = pd.read_parquet(DATA / "text_scores.parquet").set_index("id").text_score
    rank = lambda s: pd.Series(s).rank(pct=True).to_numpy()  # noqa: E731
    for p in preds.values():
        p["blend: LightGBM + DistilBERT title (50/50 rank)"] = 0.5 * rank(p[GBM]) + 0.5 * rank(p.id.map(text).to_numpy())
    base = preds["v1"]
    y, pts, days = base.viral.to_numpy(), base.points.to_numpy(), day(base)
    out = {}
    for r, p in preds.items():
        assert (p.id.to_numpy() == base.id.to_numpy()).all(), "test posts differ between runs"
        models = [c for c in p.columns if c not in ("id", "time", "points", "viral")]
        out[r] = {}
        for m in models:
            s = scores(y, p[m].to_numpy(float), days, pts)
            entry = {"test": {k: s[k] for k in METRICS}}
            if r != "v1" and m in base and m in KEEP:
                entry["vs_v1"] = {k: paired(y, base[m].to_numpy(float), p[m].to_numpy(float), days, pts, k) for k in ("precision_at_10_per_day", "pr_auc")}
            out[r][m] = entry
    (ROOT / "reports" / "versions.json").write_text(json.dumps(out, indent=1))
    keep = KEEP
    print("| model | " + " | ".join(preds) + " |\n|---" * 1 + "|---" * len(preds) + "|")
    for m in keep:
        cells = []
        for r in preds:
            e = out[r].get(m)
            if not e:
                cells.append("")
                continue
            c = f"{e['test']['precision_at_10_per_day']:.3f}"
            if "vs_v1" in e:
                d = e["vs_v1"]["precision_at_10_per_day"]
                c += f" ({d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}])"
            cells.append(c)
        print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
