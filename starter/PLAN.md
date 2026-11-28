# HackerNews Intelligence: team plan (1 week + Monday)

Goal: at posting time, rank today's new HN stories by their chance to pass 100 points (Engine 1), and recap what was
trending over the last 14 days with cited posts (Engine 2, Trend RAG). Graded on the modelling: a clear baseline,
models that beat it on test weeks you never tuned on, and an honest story of what helped.

## What this starter gives you

- `get_data.py`: every story from Jan 2025 on via Algolia (~630k). `num_comments` is stored but known only after the
  fact: **never a feature**.
- `hnintel/ml_logic/data.py`: `load()` with the time split (UTC): train < 2026-09-01, val 2026-09-04 .. 2026-10-20,
  test 2026-10-24 .. 2026-11-19 (gaps so points settle and nothing leaks across).
- `hnintel/baseline.py`: the dummy, scored with the metrics below.
- `hnintel/collector.py`: a live collector (official API, every 5 min) for the optional early-signal engine.

```bash
uv sync && uv run python get_data.py && uv run python -m hnintel.baseline
```

## Metrics (report these, every day)

- **Precision at 10 per day** (main) and its **lift** over the day's base rate (~4.3% of stories go viral): of the
  10 stories you'd put on top each day, how many passed 100 points?
- **Daily Spearman** between your score and the real points: does the whole ranking make sense, not just the top?
- PR-AUC as a technical check. Bootstrap intervals resample **whole days**.

## Rules

- Tune on val, then refit on train + val and score the test weeks **once**.
- History features (an author's or a domain's past viral rate) only from posts **settled at least 3 days before**
  the post you predict. Add an assert that forbidden columns never reach the model.
- If you clean the training data, make a **new data version** next to v1 and compare on the same test posts.

## Days

| day | what | done when |
|---|---|---|
| Mon | data + time split; dummy scored; collector running | dummy row in the table |
| Tue | TF-IDF title + logistic; metadata (hour, Show/Ask/Launch HN, length); author / domain / URL history | ablation: title, metadata, history |
| **Wed** | **first trained model, ablation table** | beats the dummy on val, with intervals |
| Thu | LightGBM on metadata + history + title embeddings (MiniLM); trends: clustering of the last 14 days | LightGBM row; topic clusters you can name |
| Fri | Trend RAG (an LLM writes the recap, every claim cites post ids; check the ids exist); test once | test table + 10 recaps read by hand |
| (Mon) | API + app (title A/B helper, trends page); pitch | demo on today's stories |

## Roles (4 people)

data + evaluation (split, leakage asserts, metrics, the final test run) · Engine 1 models · Engine 2 trends + RAG ·
API + app (+ the live collector).

## What to expect (from our reference build)

- The team's model on the slides (title + metadata) gets roughly 2 viral stories in the daily top 10; author, domain
  and URL history add a little; LightGBM with title embeddings gets about 3. That is ~7× the base rate: good for a
  problem this noisy.
- Cleaning the training data (spam-like authors, reposts, tiny titles, LLM-flagged spam) did **not** help: those
  posts are also in the test weeks, and the model needs them as negatives. Try it, but measure it.
- Predicting log(points) with a regression ranks the whole day better (higher Spearman) even when it doesn't win the
  top 10.
