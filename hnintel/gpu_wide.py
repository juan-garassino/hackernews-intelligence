"""GPU job: the fine-tuning rung for HackerNews. One network, trained end to end on the training weeks:
  title tower    DistilBERT (KerasHub), fine-tuned, [CLS] vector
  feature tower  the LightGBM's numeric features (metadata, author / domain / URL history, queue), 2 dense layers
  head           both joined → dense → P(> 100 points)
Input: data/wide.parquet (hnintel.export_wide). Trained on train only, val loss printed per epoch, predictions for val
and test → /out/wide_scores.parquet (scored locally against the LightGBM on the same test weeks).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

PRESET = os.getenv("TEXT_PRESET", "distil_bert_base_en_uncased")
EPOCHS = int(os.getenv("EPOCHS", "2"))
TARGET = os.getenv("TARGET", "viral")  # viral (P > 100 points) or log_points (continuous: log(1 + points))
log = logging.getLogger("gpu_wide")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import keras
    import keras_hub
    import torch
    assert torch.cuda.is_available(), "no GPU"
    log.info("backend %s on %s", keras.backend.backend(), torch.cuda.get_device_name(0))
    keras.utils.set_random_seed(42)
    df = pd.read_parquet("data/wide.parquet")
    fcols = [c for c in df.columns if c.startswith("f_")]
    pre = keras_hub.models.DistilBertTextClassifierPreprocessor.from_preset(PRESET, sequence_length=32)

    def inputs(d: pd.DataFrame) -> dict:
        titles = d.title.fillna("").tolist()
        tok, mask = [], []
        for i in range(0, len(titles), 50_000):
            x = pre(titles[i:i + 50_000])
            x = x[0] if isinstance(x, tuple) else x
            tok.append(keras.ops.convert_to_numpy(x["token_ids"])); mask.append(keras.ops.convert_to_numpy(x["padding_mask"]))
        return {"token_ids": np.concatenate(tok).astype("int32"), "padding_mask": np.concatenate(mask).astype("bool"),
                "features": d[fcols].to_numpy("float32")}

    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    Xtr, Xva, Xte = inputs(tr), inputs(va), inputs(te)
    log.info("tokenised: train %d, val %d, test %d", len(tr), len(va), len(te))

    backbone = keras_hub.models.DistilBertBackbone.from_preset(PRESET)
    t_in = keras.Input((32,), dtype="int32", name="token_ids")
    m_in = keras.Input((32,), dtype="bool", name="padding_mask")
    f_in = keras.Input((len(fcols),), name="features")
    cls = backbone({"token_ids": t_in, "padding_mask": m_in})[:, 0, :]
    text = keras.layers.Dropout(0.1)(keras.layers.Dense(128, activation="relu")(cls))
    feat = keras.layers.Dense(128, activation="relu")(keras.layers.Dense(128, activation="relu")(f_in))
    h = keras.layers.Dropout(0.2)(keras.layers.Dense(128, activation="relu")(keras.layers.Concatenate()([text, feat])))
    out = keras.layers.Dense(1, activation="sigmoid" if TARGET == "viral" else None, dtype="float32")(h)
    model = keras.Model({"token_ids": t_in, "padding_mask": m_in, "features": f_in}, out)
    if TARGET == "viral":
        model.compile(optimizer=keras.optimizers.AdamW(3e-5, weight_decay=0.01), loss="binary_crossentropy",
                      metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
    else:
        model.compile(optimizer=keras.optimizers.AdamW(3e-5, weight_decay=0.01), loss="mse")
    target = (lambda d: d.viral.to_numpy("float32")) if TARGET == "viral" else (lambda d: np.log1p(d.points.to_numpy()).astype("float32"))
    t0 = time.perf_counter()
    hist = model.fit(Xtr, target(tr), validation_data=(Xva, target(va)),
                     batch_size=256, epochs=EPOCHS, verbose=2)
    rows = pd.concat([va, te])
    p = np.concatenate([model.predict(Xva, batch_size=1024, verbose=0).ravel(), model.predict(Xte, batch_size=1024, verbose=0).ravel()])
    Path("/out").mkdir(exist_ok=True)
    pd.DataFrame({"id": rows.id.to_numpy(), "split": rows.split.to_numpy(), "wide_score": p}).to_parquet(f"/out/wide_scores_{TARGET}.parquet")
    Path(f"/out/wide_{TARGET}.json").write_text(json.dumps({"preset": PRESET, "target": TARGET, "epochs": EPOCHS, "features": fcols, "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
                                                  "seconds": time.perf_counter() - t0}, indent=1))
    log.info("done in %.0f s", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
