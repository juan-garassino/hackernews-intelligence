# Baselines, then logistic regression vs LightGBM: same data, same features

Test: 27,493 stories, 4.3% viral. Trained on 595,206 earlier stories.

| model | precision@10 per day | lift | PR-AUC | daily Spearman |
|---|---|---|---|---|
| baseline: most frequent (never viral) | 0.033 | 0.8× | 0.043 | nan |
| baseline: random ranking | 0.041 | 0.9× | 0.044 | 0.003 |
| shortcut: Show / Ask / Launch HN only (logistic) | 0.070 | 1.6× | 0.049 | 0.125 |
| shortcut: the domain's past viral rate only | 0.170 | 3.9× | 0.077 | 0.076 |
| logistic | metadata | 0.115 | 2.6× | 0.072 | 0.076 |
| LightGBM | metadata | 0.181 | 4.2× | 0.082 | 0.096 |
| logistic | metadata + title (MiniLM) | 0.170 | 3.9× | 0.094 | 0.164 |
| LightGBM | metadata + title (MiniLM) | 0.219 | 5.0× | 0.107 | 0.176 |
| logistic | metadata + context | 0.207 | 4.7× | 0.106 | 0.122 |
| LightGBM | metadata + context | 0.237 | 5.4× | 0.122 | 0.178 |
| logistic | metadata + context + title (MiniLM) | 0.237 | 5.4× | 0.121 | 0.197 |
| LightGBM | metadata + context + title (MiniLM) | 0.296 | 6.8× | 0.141 | 0.223 |
| logistic | metadata + context + title (TF-IDF) | 0.248 | 5.7× | 0.127 | 0.196 |
| DistilBERT fine-tuned | title only | 0.237 | 5.4× | 0.119 | 0.374 |
| blend 50/50 | LightGBM (everything) + DistilBERT | 0.293 | 6.7× | 0.154 | 0.353 |

LightGBM − logistic, same features (PR-AUC, 95% interval over resampled days):

- LightGBM | metadata vs logistic | metadata: [+0.002, +0.018]
- LightGBM | metadata + title (MiniLM) vs logistic | metadata + title (MiniLM): [+0.003, +0.024]
- LightGBM | metadata + context vs logistic | metadata + context: [+0.010, +0.027]
- LightGBM | metadata + context + title (MiniLM) vs logistic | metadata + context + title (MiniLM): [+0.013, +0.027]