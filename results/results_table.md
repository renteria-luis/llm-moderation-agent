| System | Precision | Recall | F1 (95% CI) | Cost / 1k questions | p50 latency | p95 latency | % to LLM | % to humans | LLM reliability |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (TF-IDF + logistic regression) | 0.576 | 0.669 | 0.619 (0.547-0.685) | $0.0000 | 0.2 ms | 0.3 ms | 0.0% | 0.0% | - |
| Cascade: baseline + LLM without tools | 0.702 | 0.702 | 0.702 (0.633-0.764) | $0.0196 | 0.2 ms | 660 ms | 9.6% | 0.0% | 99.5% |
| Cascade: baseline + agent with tools | 0.704 | 0.653 | 0.678 (0.605-0.743) | $0.0566 | 0.2 ms | 1,435 ms | 9.6% | 0.0% | 99.0% |
| Cascade: baseline + agent + human review | 0.782 | 0.782 | 0.782 (0.722-0.836) | $0.0566 | 0.2 ms | 1,435 ms | 9.6% | 2.8% | 99.0% |
