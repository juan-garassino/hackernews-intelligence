# The DistilBERT title score as a feature (stacking)

Level 2 = logistic regression fitted on the 46,673 validation stories; weights (standardised): LightGBM 0.87, DistilBERT 0.42. Test, scored once:

| model | P@10/day | lift | PR-AUC | Spearman |
|---|---|---|---|---|
| LightGBM everything (train + val, the table's best) | 0.311 | 7.1× | 0.139 | 0.219 |
| LightGBM everything (train only, level 1) | 0.281 | 6.4× | 0.137 | 0.215 |
| blend 50/50 by rank (fixed) | 0.304 | 6.9× | 0.154 | 0.350 |
| stacked: logistic on LightGBM + DistilBERT (fit on val) | 0.311 | 7.1× | 0.163 | 0.302 |

PR-AUC vs the table's best, 95% interval over resampled test days:

- LightGBM everything (train only, level 1) − LightGBM everything (train + val, the table's best): [-0.007, +0.002]
- blend 50/50 by rank (fixed) − LightGBM everything (train + val, the table's best): [+0.003, +0.027]
- stacked: logistic on LightGBM + DistilBERT (fit on val) − LightGBM everything (train + val, the table's best): [+0.015, +0.033]