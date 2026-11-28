"""Calibrated probabilities for the served model (models/engine1.joblib), so "30%" means 30% in the app.

The served LightGBM was refit on train + val, so the calibrator needs predictions it did not train on: a twin LightGBM
(same features, same number of rounds) is fitted on train only and predicts the validation weeks; an isotonic map
fitted there is applied to the served model's test predictions. Rankings don't change (the map is monotone), so
precision at 10 per day stays the same; Brier score and the reliability table show the effect.

    uv run python -m hnintel.calibrate     # → reports/calibration.json, adds "calibrator" to models/engine1.joblib
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from hnintel.ml_logic.data import DATA, ROOT, load
from hnintel.ml_logic.features import assert_no_leak, history, metadata, queue
from hnintel.ml_logic.model import gbm_fit

log = logging.getLogger("calibrate")
GBM = "LightGBM: metadata + history + MiniLM title embedding"


def reliability(y: np.ndarray, p: np.ndarray, bins=(0, .02, .05, .1, .2, .3, .5, 1.0001)) -> list[dict]:
    out = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & (p < b)
        if m.sum():
            out.append({"predicted": f"{a:.0%}-{min(b, 1):.0%}", "stories": int(m.sum()), "mean_predicted": float(p[m].mean()), "share_viral": float(y[m].mean())})
    return out


def brier_skill(y, p):
    return float(1 - np.mean((p - y) ** 2) / np.mean((y.mean() - y) ** 2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    m = joblib.load(ROOT / "models" / "engine1.joblib")
    df = load()
    prior = df.loc[df.split == "train", "viral"].mean()
    X = pd.concat([metadata(df), history(df, prior), queue(df)], axis=1)
    assert_no_leak(list(X.columns))
    df = pd.concat([df, X], axis=1)
    emb = np.load(DATA / "minilm.npy", mmap_mode="r")
    order = pd.read_parquet(DATA / "stories.parquet", columns=["id"]).id.to_numpy()
    rows = pd.Series(np.arange(len(order)), index=order).loc[df.id.to_numpy()].to_numpy()

    def mat(mask):
        base = df.loc[mask, m["cols"]].to_numpy(np.float32)
        return np.hstack([base, np.asarray(emb[rows[mask.to_numpy()]], dtype=np.float32)]) if m["embeddings"] else base
    tr, va = df.split.eq("train"), df.split.eq("val")
    rounds = m["gbm"].num_trees()
    log.info("twin model on train only, %d rounds", rounds)
    twin = gbm_fit(mat(tr), df.viral[tr], rounds=rounds)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(twin.predict(mat(va)), df.viral[va])
    test = pd.read_parquet(ROOT / "reports" / "engine1_test_predictions_v1.parquet")
    y, raw = test.viral.to_numpy(), test[GBM].to_numpy()
    cal = iso.predict(raw)
    out = {"rounds": rounds, "brier_skill": {"raw": brier_skill(y, raw), "calibrated": brier_skill(y, cal)},
           "mean_predicted": {"raw": float(raw.mean()), "calibrated": float(cal.mean()), "actual": float(y.mean())},
           "reliability": {"raw": reliability(y, raw), "calibrated": reliability(y, cal)}}
    (ROOT / "reports" / "calibration.json").write_text(json.dumps(out, indent=1))
    m["calibrator"] = iso
    joblib.dump(m, ROOT / "models" / "engine1.joblib")
    print(json.dumps({k: v for k, v in out.items() if k != "reliability"}, indent=1))
    for k in ("raw", "calibrated"):
        print(k, [(r["predicted"], r["stories"], round(r["mean_predicted"], 3), round(r["share_viral"], 3)) for r in out["reliability"][k]])


if __name__ == "__main__":
    main()
