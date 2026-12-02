# Baselines, then logistic regression vs LightGBM: same data, same features

Test: 27,422 stories, 4.3% viral. Trained on 595,144 earlier stories.

| model | precision@10 per day | lift | PR-AUC | daily Spearman |
|---|---|---|---|---|
| baseline: most frequent (never viral) | 0.033 | 0.8× | 0.043 | nan |
| baseline: random ranking | 0.052 | 1.2× | 0.043 | -0.003 |
| shortcut: Show / Ask / Launch HN only (logistic) | 0.093 | 2.1× | 0.049 | 0.125 |
| shortcut: the domain's past viral rate only | 0.167 | 3.8× | 0.077 | 0.073 |
| logistic | metadata | 0.115 | 2.6× | 0.072 | 0.076 |
| LightGBM | metadata | 0.167 | 3.8× | 0.082 | 0.096 |
| logistic | metadata + title (MiniLM) | 0.167 | 3.8× | 0.094 | 0.163 |
| LightGBM | metadata + title (MiniLM) | 0.193 | 4.4× | 0.101 | 0.163 |
| logistic | metadata + context | 0.207 | 4.7× | 0.106 | 0.120 |
| LightGBM | metadata + context | 0.241 | 5.5× | 0.122 | 0.176 |
| logistic | metadata + context + title (MiniLM) | 0.237 | 5.4× | 0.121 | 0.195 |
| LightGBM | metadata + context + title (MiniLM) | 0.311 | 7.1× | 0.139 | 0.219 |
| logistic | metadata + context + title (TF-IDF) | 0.248 | 5.7× | 0.127 | 0.194 |
| DistilBERT fine-tuned | title only | 0.237 | 5.4× | 0.119 | 0.374 |
| blend 50/50 | LightGBM (everything) + DistilBERT | 0.304 | 6.9× | 0.154 | 0.350 |

LightGBM − logistic, same features (PR-AUC, 95% interval over resampled days):

- LightGBM | metadata vs logistic | metadata: [+0.002, +0.017]
- LightGBM | metadata + title (MiniLM) vs logistic | metadata + title (MiniLM): [-0.002, +0.015]
- LightGBM | metadata + context vs logistic | metadata + context: [+0.009, +0.026]
- LightGBM | metadata + context + title (MiniLM) vs logistic | metadata + context + title (MiniLM): [+0.011, +0.025]