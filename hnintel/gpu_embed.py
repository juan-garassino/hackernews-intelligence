"""GPU job: embed every title with all-MiniLM-L6-v2 → /out/minilm.npy (row order = data/stories.parquet)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def main() -> None:
    titles = pd.read_parquet("data/stories.parquet", columns=["title"]).title.fillna("").tolist()
    t0 = time.perf_counter()
    E = SentenceTransformer("all-MiniLM-L6-v2", device="cuda").encode(titles, batch_size=512, normalize_embeddings=True,
                                                                       show_progress_bar=False).astype(np.float32)
    Path("/out").mkdir(exist_ok=True)
    np.save("/out/minilm.npy", E)
    Path("/out/minilm.json").write_text(json.dumps({"rows": len(E), "seconds": time.perf_counter() - t0}))
    print("done", E.shape, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
