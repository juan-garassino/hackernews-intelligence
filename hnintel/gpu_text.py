"""GPU job: fine-tune DistilBERT (KerasHub) on titles to predict log(1 + points). Trained on the train split only;
predictions for val and test go to /out/text_scores.parquet (blended with LightGBM on val, scored on test locally)."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hnintel.ml_logic.data import load

PRESET = os.getenv("TEXT_PRESET", "distil_bert_base_en_uncased")
EPOCHS = int(os.getenv("EPOCHS", "1"))
log = logging.getLogger("gpu_text")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import keras
    import keras_hub
    import torch
    assert torch.cuda.is_available(), "no GPU"
    log.info("backend %s on %s", keras.backend.backend(), torch.cuda.get_device_name(0))
    df = load()
    tr, other = df[df.split == "train"], df[df.split.isin(["val", "test"])]
    y = np.log1p(tr.points.to_numpy()).astype("float32")
    pre = keras_hub.models.DistilBertTextClassifierPreprocessor.from_preset(PRESET, sequence_length=32)
    model = keras_hub.models.DistilBertTextClassifier.from_preset(PRESET, num_classes=1, activation=None, preprocessor=pre)
    model.compile(optimizer=keras.optimizers.AdamW(5e-5, weight_decay=0.01), loss="mse")
    t0 = time.perf_counter()
    model.fit(tr.title.fillna("").tolist(), y, batch_size=256, epochs=EPOCHS, verbose=2)
    p = model.predict(other.title.fillna("").tolist(), batch_size=1024, verbose=0).ravel()
    Path("/out").mkdir(exist_ok=True)
    pd.DataFrame({"id": other.id.to_numpy(), "split": other.split.to_numpy(), "text_score": p}).to_parquet("/out/text_scores.parquet")
    Path("/out/text.json").write_text(json.dumps({"preset": PRESET, "epochs": EPOCHS, "train_rows": len(tr), "seconds": time.perf_counter() - t0}))
    log.info("done in %.0f s", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
