# XGBoost vs LightGBM, and two new features

Validation (train → val; choices made here):

| model | P@10/day | lift | PR-AUC | Spearman | rounds |
|---|---|---|---|---|---|
| LightGBM | base + title (MiniLM) | 0.338 | 7.7× | 0.166 | 0.205 | 692 |
| XGBoost | base + title (MiniLM) | 0.343 | 7.8× | 0.166 | 0.202 | 540 |
| LightGBM | base + points history + title (MiniLM) | 0.338 | 7.7× | 0.170 | 0.228 | 649 |
| LightGBM | base + title neighbours + title (MiniLM) | 0.313 | 7.1× | 0.166 | 0.213 | 423 |
| LightGBM | base + both + title (MiniLM) | 0.353 | 8.1× | 0.170 | 0.235 | 558 |
| XGBoost | base + both + title (MiniLM) | 0.334 | 7.6× | 0.169 | 0.232 | 324 |

Chosen on validation: **LightGBM | base + both + title (MiniLM)**. Test (refit on train + val, scored once):

| model | P@10/day | lift | PR-AUC | Spearman |
|---|---|---|---|---|
| LightGBM | base + title (MiniLM) | 0.296 | 6.8× | 0.141 | 0.223 |
| XGBoost | base + title (MiniLM) | 0.300 | 6.9× | 0.140 | 0.223 |
| LightGBM | base + both + title (MiniLM) | 0.293 | 6.7× | 0.144 | 0.252 |
| XGBoost | base + both + title (MiniLM) | 0.296 | 6.8× | 0.142 | 0.250 |

PR-AUC vs LightGBM | base + title (MiniLM), 95% interval over resampled test days:

- XGBoost | base + title (MiniLM) − LightGBM | base + title (MiniLM): [-0.006, +0.004]
- LightGBM | base + both + title (MiniLM) − LightGBM | base + title (MiniLM): [-0.002, +0.008]
- XGBoost | base + both + title (MiniLM) − LightGBM | base + title (MiniLM): [-0.003, +0.006]