# The DistilBERT title score as a feature (stacking)

Level 2 = logistic regression fitted on the 46,697 validation stories; weights (standardised): LightGBM 0.86, DistilBERT 0.42. Test, scored once:

| model | P@10/day | lift | PR-AUC | Spearman |
|---|---|---|---|---|
| LightGBM everything (train + val, the table's best) | 0.296 | 6.8× | 0.141 | 0.223 |
| LightGBM everything (train only, level 1) | 0.304 | 7.0× | 0.139 | 0.217 |
| blend 50/50 by rank (fixed) | 0.293 | 6.7× | 0.154 | 0.353 |
| stacked: logistic on LightGBM + DistilBERT (fit on val) | 0.322 | 7.4× | 0.164 | 0.304 |

PR-AUC vs the table's best, 95% interval over resampled test days:

- LightGBM everything (train only, level 1) − LightGBM everything (train + val, the table's best): [-0.006, +0.003]
- blend 50/50 by rank (fixed) − LightGBM everything (train + val, the table's best): [+0.002, +0.024]
- stacked: logistic on LightGBM + DistilBERT (fit on val) − LightGBM everything (train + val, the table's best): [+0.016, +0.032]