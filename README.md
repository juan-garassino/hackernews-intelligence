# HackerNews Intelligence (reference MVP, private)

Three engines, as on the team's slides plus one addition:
1. **Engine 1, at posting time**: rank today's new stories by their chance to pass 100 points.
2. **Engine 2, 14-day Trend RAG**: an LLM recaps what went viral in the last 14 days; every claim cites post ids.
3. **Engine 3, live early signal** (addition): after 30/60 minutes, will a story pass 100? Needs a few days of the
   live collector's data.

Data: every story from 2025-01-01 to 2026-11-20 through Algolia (629,752). `num_comments` is stored but known only
afterwards: an assert keeps it (and every post-hoc column) out of the features.

## Engine 1 results (test: 2026-10-24 .. 2026-11-19, 27,493 stories, 4.3% viral, never used for any choice)

Tuned on val (2026-09-04 .. 2026-10-20), refit on train + val, scored once.

| step | model | precision@10 per day | lift | daily Spearman | PR-AUC |
|---|---|---|---|---|---|
| baseline | base rate | 0.033 | 0.8× | – | 0.043 |
| | metadata only (hour, Show/Ask/Launch HN, length, keyword flags), logistic | 0.115 | 2.6× | 0.076 | 0.072 |
| | title only, TF-IDF logistic | 0.148 | 3.4× | 0.201 | 0.090 |
| slides' model | title + metadata, TF-IDF logistic | 0.196 | 4.5× | 0.175 | 0.106 |
| | + author, domain and URL history (settled ≥ 3 days before) | 0.219 | 5.0× | 0.196 | 0.127 |
| **best top 10** | **LightGBM: metadata + history + queue + MiniLM title embedding** | **0.296** | **6.8×** | 0.223 | 0.141 |
| best ranking | LightGBM regression on log(points) | 0.256 | 5.8× | **0.392** | 0.133 |
| | LightGBM lambdarank per day | 0.252 | 5.8× | 0.225 | 0.127 |
| transfer (text) | DistilBERT fine-tuned on titles (KerasHub, RunPod), alone | 0.237 | – | 0.374 | 0.119 |
| | LightGBM + DistilBERT, 50/50 rank blend (weight fixed in advance) | 0.293 | – | 0.353 | **0.154** |

- About **3 of the 10 stories the model puts on top each day go viral**, against 2 for the slides' model and
  ~0.3 by chance. The LightGBM's PR-AUC beats the slides' model with a 95% interval of [+0.021, +0.048]
  (bootstrap over whole days). Shuffled labels give 0.048: no leak.
- What the model uses most: the domain's and the author's past viral rate, capitals in the title, length, the URL.
- **Metrics**: precision at 10 per day (the product: "the 10 stories to watch today") and its lift over the day's
  base rate; daily Spearman with the real points (is the whole day ranked well?); PR-AUC as a check.

## Data versions: does healthier training data help? ("garbage in, garbage out")

The test posts never change. Each version only removes posts from **training**; same model settings as v1
(`ROUNDS_FROM`), so only the data changes. In brackets: paired difference to v1, 95% interval over resampled days.

| version | training data | rows | LightGBM classifier | regression on log(points) |
|---|---|---|---|---|
| v1 | all posts | 548,509 | 0.296 | 0.256 |
| v2 | minus spam-like authors (≥ 50 posts, < 0.5% viral), domains never viral (≥ 100 posts), titles under 3 words, non-Latin titles, URL reposts within 30 days | 462,939 | 0.293 (−0.003 [−0.044, +0.037]) | 0.270 (+0.016 [−0.024, +0.052]) |
| v3 | v2, last 12 months only | 262,353 | 0.278 (−0.018 [−0.065, +0.030]) | 0.274 (+0.019 [−0.007, +0.050]) |
| v4 | v2 minus the titles Claude Haiku 5.5 rated 0/5 (spam, off-topic; 23,465) | 445,552 | 0.278 (−0.018 [−0.052, +0.015]) | 0.263 (+0.008 [−0.022, +0.037]) |
| v1 + LLM feature | all posts, Haiku's 0-5 title score as a feature | 548,509 | 0.296 (−0.000 [−0.026, +0.030]) | 0.267 (+0.012 [−0.011, +0.041]) |
| v4 + LLM feature | v4 + the feature | 445,552 | 0.274 (−0.022 [−0.063, +0.015]) | 0.281 (+0.027 [−0.015, +0.067]) |

Precision at 10 per day. Full table: `reports/versions.md`, numbers in `reports/versions.json`.

**Conclusion: cleaning did not help, and an LLM rating of every title (628k titles, $3.07 with Haiku) did not
either.** Every interval contains zero. The "garbage" (spam, reposts, tiny titles) is also in the test weeks, and
the model needs it as negative examples: it already learns that spam-like domains and authors don't go viral. The
Haiku score became the 5th most used feature, but it repeats what the history features already say. The regression
gains a little from every cleaner version (+0.01 to +0.03, not significant): with fewer junk posts, log(points)
is less dominated by the many 1-point posts. The ceiling here is the signal (a title and a domain say only so much
about tomorrow's front page), not label noise.

## Pushing the ceiling (2026-11-28): fine-tuning, new features, calibration

Paired against the best model before (LightGBM + embeddings, 2.96 viral in the daily top 10), same test weeks.

| step | daily top 10 | difference [95%] | Spearman | PR-AUC |
|---|---|---|---|---|
| 🔧 two-tower network (`hnintel.gpu_wide`, RunPod): fine-tuned DistilBERT title tower + feature tower, binary target | 2.85 | −0.11 [−0.52, +0.35] ➖ | 0.23 | 0.142 |
| 🔧 same, **continuous** target log(1 + points) | 2.81 | −0.13 [−0.67, +0.41] ➖ | **0.39** | 0.142 |
| 🔧 two-tower + LightGBM, 50/50 rank blend | 2.89 | ➖ | 0.25 | **0.151**, +0.010 [+0.003, +0.017] ✅ |
| 🆕 + rising topics (`FEATURE_TOPIC=1`: topic share 14 d, rise vs 8 weeks, viral rate, past days only) | 2.81 | −0.15 [−0.37, +0.11] ➖ | 0.23 | 0.138 |
| 🆕 + same-event crowding (`FEATURE_EVENT=1`: near-duplicate titles in the last 24 h, similar viral stories 3-30 d before) | 3.00 | +0.04 [−0.26, +0.41] ➖ | 0.23 | 0.140 |
| 🆕 two-tower + both new features | 2.52-2.70 | ➖ | 0.40 | 0.140 |
| 🎚️ isotonic calibration (`hnintel.calibrate`) | ranking unchanged | | | Brier skill 0.048 → 0.046: not needed, the raw probabilities already match (20-30% predicted → 24% viral) |

**Conclusion: at posting time the ceiling is ~3 viral stories in the daily top 10.** The new features carry signal on their
own (a crowded event is 6% viral vs 4.4%; a topic that was a hit before 9.6%) but the model already knows it through the
author / domain history and the title embedding: informative but redundant. Fine-tuning a bigger text model does not help
when the input itself is the limit (the opposite of Chart Check). Training on the continuous target gives the best ranking
of the whole day. The next level needs new information: early votes (Engine 3).

## Engine 2: 14-day Trend RAG (as of 2026-11-19)

610 viral posts out of 14,488 in the window, embedded with MiniLM, clustered (k = 20; stability between runs
ARI 0.61), keywords by c-TF-IDF. For each question the top posts by similarity, grouped by cluster, go to
`openai/gpt-oss-120b` on Groq's free tier, which must cite post ids.
- With retrieval: 96% of citations valid (5 invalid of 108, removed automatically), every bullet cited, cited posts
  twice as relevant to the question as with random retrieval (0.31 vs 0.15).
- Rising topics without an LLM (`reports/trends/rising_topics.csv`): share of a cluster in the last 14 days vs
  the 8 weeks before (binomial z), e.g. outages/obituaries z 3.9, space/climate 3.4, hacks/breaches 2.6.

## Engine 3: live early signal

`hn-collector.timer` (systemd user timer) records score and comments of every story younger than 8 h, every 5 min,
into `data/live.sqlite` (701 stories, 87 runs by 2026-11-28). `python -m hnintel.live --age 60` needs 30 viral
stories with final scores: not enough yet (3). Laptop sleep = gaps (logged). Stop it:
`systemctl --user disable --now hn-collector.timer`.

## Same data, every model (2026-12-01/02)

Baselines, then logistic regression vs LightGBM on exactly the same columns (`X_y.md`), block by block, then a title
model. Test: 2026-10-24 .. 2026-11-19.

| result | where |
|---|---|
| baselines → logistic vs LightGBM → DistilBERT (LightGBM wins at every step) | `reports/same_data.md` (`hnintel.same_data`) |
| XGBoost vs LightGBM (a tie) and two new history features (no test gain) | `reports/xgb_features.md` (`hnintel.xgb_features`) |
| best model: LightGBM + DistilBERT stacked by a logistic fitted on val (P@10 0.32, PR-AUC 0.164) | `reports/stack_text.md` (`hnintel.stack_text`) |
| the luck ceiling: the same link posted twice correlates only 0.29 | `reports/same_link.md` (`hnintel.same_link`) |
| reproduced from another copy of the same Algolia snapshot (to 30 Nov) | `reports/theirdata_*.md` |
| deck: data, models, one feature, conclusion | `slides/hackernews.html` (the earlier combined deck: `slides/same-data.html`) |

Metric: **precision@k per day** = each test day, the k stories ranked highest; the share that went viral (> 100
points). With ~1,000 stories a day and 4.3% viral, random picks score ~0.04. k = 10 here; at k = 20 the best LightGBM
scores 0.254 (5.9× chance).

## How to run

```bash
uv sync
make data                                     # Algolia download → data/stories.parquet
make embed                                    # RunPod: MiniLM title embeddings → data/minilm.npy
uv run python -m hnintel.train                # Engine 1, v1 → reports/engine1_v1.json (rename from engine1.json if needed)
for v in v2 v3; do DATA_VERSION=$v ROUNDS_FROM=reports/engine1_v1.json uv run python -m hnintel.train; done
uv run python -m hnintel.llm_rate             # Haiku rates every title (~$3.10), then v4 / FEATURE_LLM=1 runs
uv run python -m hnintel.compare > reports/versions.md
make trends                                   # Engine 2 (GROQ_API_KEY from the shell)
make live                                     # Engine 3, once enough live data
make api / make app / make test               # the add-on
```

Each training run takes about 1 h on this laptop (4 cores, ~9 GB RAM); run them one at a time. API keys come from
the shell, never from a file in this folder.

## Files

| path | what |
|---|---|
| `get_data.py` | Algolia download |
| `hnintel/ml_logic/data.py` | load, time split, `unhealthy()` = data versions v2-v4 |
| `hnintel/ml_logic/features.py` | metadata, history (settled ≥ 3 days), queue features, leakage assert |
| `hnintel/ml_logic/model.py` | metrics (precision@10/day, lift, Spearman), TF-IDF models, LightGBM helpers |
| `hnintel/train.py` | Engine 1, every model, one data version per run |
| `hnintel/compare.py` | data versions, paired by day |
| `hnintel/llm_rate.py` | Haiku title rater (batches of 40, cached in `data/llm_rate.parquet`) |
| `hnintel/gpu_embed.py`, `gpu_text.py` | RunPod jobs: MiniLM embeddings, DistilBERT regression |
| `hnintel/trends.py` | Engine 2 |
| `hnintel/collector.py`, `live.py` | Engine 3 |
| `hnintel/api/fast.py`, `app.py` | API + Streamlit |
