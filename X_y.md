# HackerNews Intelligence: X, y and preprocessing

## X: only what is known the moment a story is posted
title, URL (→ website), author, posting time, and the posts before it. Points, comments and rank come later: an
assert keeps every after-the-fact column out of the features.

## y: viral = more than 100 points (4.3–4.5% of stories)

## Data and splits (by time, never shuffled)
629,752 stories, 2025-01-01 → 2026-11-20 (HN Algolia API).

| part | dates (UTC) | use |
|---|---|---|
| train | before 2026-09-01 | fit |
| val | 2026-09-04 → 2026-10-20 | LightGBM's number of rounds, then refit on train + val |
| test | 2026-10-24 → 2026-11-19 (27,493 stories) | scored once |

3-day gaps between the parts: a post's points settle in about 3 days.

## Preprocessing: built once, the same rows and the same columns for every model
| block | columns | how |
|---|---|---|
| metadata | hour (sin, cos), weekday, title chars / words, share of capitals, has URL, Show / Ask / Launch / Tell HN | from the title, URL and time |
| keyword flags | 8 hand-written regexes (politics, death, AI, release, "(2019)", [pdf], question, number) | see the caveats |
| context: history | author and website: past posts (log), past viral rate (smoothed towards the training base rate); same URL: seen before, its best points | only posts settled ≥ 3 days earlier |
| context: queue | stories posted in the last 1 h / 6 h; same website / URL / author today (log) | only earlier posts |
| title | MiniLM sentence embedding (384 numbers), or TF-IDF of words and word pairs | TF-IDF fitted on training titles |

Per model, only what the model needs:
- **logistic regression**: StandardScaler fitted on the training rows
- **LightGBM**: the raw numbers (trees don't need scaling)
- **TF-IDF**: logistic regression only (200k sparse columns are not a LightGBM input)

At every step of the comparison (`hnintel.same_data`), both models get exactly the same columns.

## Metrics (test only, per day)
- **precision of the top 10 per day** and its lift over the day's base rate (the product: "10 stories to watch")
- **daily Spearman** with the real points (is the whole day ranked well?)
- PR-AUC as a check; paired 95% intervals by resampling whole days

## Caveats
- The keyword flags overlap with the title (TF-IDF and MiniLM already see those words) and are a human choice.
- "(2019)" and [pdf] are often added by moderators after posting, and the stored title is the final one: a possible
  leak. Check with and without them.
