"""Embed every title once with all-MiniLM-L6-v2 (384 dims), cached in data/minilm.npy, row order = stories.parquet."""
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description="Embed all titles")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(args.threads)
    titles = pd.read_parquet(ROOT / "data" / "stories.parquet", columns=["title"]).title.fillna("").tolist()
    out, part = ROOT / "data" / "minilm.npy", ROOT / "data" / "minilm.partial.npy"
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    done = np.load(part) if part.exists() else np.zeros((0, 384), np.float32)
    t0, step = time.perf_counter(), 20_000
    for k in range(len(done), len(titles), step):
        E = model.encode(titles[k:k + step], batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        done = np.concatenate([done, E])
        np.save(part, done)  # resumable
        log.info("%d / %d titles, %.0f per second", len(done), len(titles), (len(done)) / (time.perf_counter() - t0 + 1e-9))
    np.save(out, done)
    part.unlink(missing_ok=True)
    (ROOT / "data" / "minilm.seconds").write_text(str(time.perf_counter() - t0))


if __name__ == "__main__":
    main()
