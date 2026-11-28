"""Claude Haiku 5.5 reads every title once: 0 = spam / self-promotion / not for HN, 1-5 = how interesting for HN readers.

40 titles per request, structured output (an array of integers in title order). Cached in data/llm_rate.parquet;
a rerun only asks for missing titles. Used two ways: v4 training data leaves out the 0s, and the score is a feature.

    uv run python -m hnintel.llm_rate --limit 500     # try first
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "llm_rate.parquet"
MODEL, BATCH = "claude-haiku-5-5", 40
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6
SYSTEM = ("You rate Hacker News submission titles. For each title give one integer: 0 = spam, self-promotion with no "
          "substance, or clearly off-topic for Hacker News; 1 = dull or low effort; 2 = ordinary; 3 = solid; 4 = interesting; "
          "5 = the kind of post that would reach the top of the front page. Judge only the title. Return one integer per title, "
          "in the same order.")
log = logging.getLogger("llm_rate")


def ask(client: anthropic.Anthropic, ids: list[int], titles: list[str]) -> tuple[list, dict]:
    text = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles))
    schema = {"type": "object", "properties": {"scores": {"type": "array", "items": {"type": "integer", "enum": [0, 1, 2, 3, 4, 5]}}},
              "required": ["scores"], "additionalProperties": False}
    try:
        r = client.messages.create(model=MODEL, max_tokens=4000, system=SYSTEM,
                                   output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                                   messages=[{"role": "user", "content": f"{len(titles)} titles:\n{text}"}])
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        log.warning("batch failed: %s", type(e).__name__)
        return [], {}
    usage = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
    if r.stop_reason == "refusal":
        return [], usage
    try:
        scores = json.loads(next(b.text for b in r.content if b.type == "text"))["scores"]
    except (StopIteration, json.JSONDecodeError, KeyError):
        return [], usage
    if len(scores) != len(ids):  # misaligned answer: drop the batch, a rerun asks again
        return [], usage
    return list(zip(ids, scores)), usage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    df = pd.read_parquet(ROOT / "data" / "stories.parquet", columns=["id", "title"]).dropna()
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame({"id": pd.Series(dtype=int), "llm_score": pd.Series(dtype=int)})
    todo = df[~df.id.isin(done.id)].iloc[: a.limit]
    log.info("%d titles to rate (%d cached)", len(todo), len(done))
    client = anthropic.Anthropic(max_retries=6)
    chunks = [(todo.id.iloc[k:k + BATCH].tolist(), todo.title.iloc[k:k + BATCH].tolist()) for k in range(0, len(todo), BATCH)]
    rows, tin, tout = [], 0, 0
    with ThreadPoolExecutor(a.workers) as pool:
        for n, (got, usage) in enumerate(pool.map(lambda c: ask(client, *c), chunks), 1):
            rows += got
            tin, tout = tin + usage.get("in", 0), tout + usage.get("out", 0)
            if n % 200 == 0 or n == len(chunks):
                new = pd.DataFrame(rows, columns=["id", "llm_score"])
                pd.concat([done, new]).drop_duplicates("id").to_parquet(OUT)
                log.info("%d/%d batches, %d rated, $%.3f", n, len(chunks), len(rows), tin * PRICE_IN + tout * PRICE_OUT)


if __name__ == "__main__":
    main()
