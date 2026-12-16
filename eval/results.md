# Evaluation results

| date | engine | chunk | overlap | top_k | min_score | hit@k | MRR | correct refusals | false refusals |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-16 | classic | 800 | 150 | 5 | 0.45 | 0.84 | 0.537 | 1.0 | 0.04 |
| 2026-12-16 | classic | 800 | 150 | 5 | 0.45 | 0.84 | 0.537 | 1.0 | 0.04 |
| 2026-12-16 | langchain | 800 | 150 | 5 | 0.45 | 0.88 | 0.543 | 1.0 | 0.04 |

Models: chat `llama3.2:3b`, embeddings `nomic-embed-text`. 25 answerable + 5 unanswerable questions.
