# llm-moderation-agent

A small moderation pipeline that labels each question `allow`, `flag` or `human_review`. A cheap classifier settles the clear cases, an LLM agent with two tools handles the uncertain ones, and whatever the agent cannot settle goes to a human-review queue.

Built over a weekend with Claude Code. See "What I decided vs. what Claude Code wrote" below.

## Results

Same test set for every row. Precision, recall and F1 are for the insincere class. Reliability is the share of LLM calls that did not fail or return invalid JSON.

| System | Precision | Recall | F1 (95% CI) | Cost / 1k questions | p50 latency | p95 latency | % to humans | Reliability |
|---|---|---|---|---|---|---|---|---|
| Baseline (TF-IDF + logistic regression) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| LLM without tools | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Agent with tools | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Full cascade | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Every number above is generated from files in `results/`.

## What it does and why

TBD

## Data

Kaggle "Quora Insincere Questions Classification", `train.csv` only. The data is not included in this repository; download it yourself after accepting the competition rules.

1,306,122 questions, 6.19% labeled insincere (`results/split_summary.json`).

| Split | Questions | Insincere | Used for |
|---|---|---|---|
| train | 1,203,622 | 74,468 | fitting the baseline, `find_similar` |
| val | 100,000 | 6,187 | baseline threshold and the LLM band |
| dev | 500 | 31 | prompt changes |
| test | 2,000 | 124 | the final table, once |

Dev and test only take questions whose normalized text (lowercase, no punctuation) appears once in the file. The 505 rows with a near-duplicate stay in train.

## How it works

The baseline is TF-IDF (word 1-2 grams, 300k features) plus logistic regression, fit on 1.2M questions in under a minute on a laptop CPU. No class weights; the threshold (0.28) is the one with the best F1 on val. On val that gives precision 0.613, recall 0.691, F1 0.650 (`results/baseline.json`). Every run is logged in `results/baseline_runs.jsonl`.

The LLM only sees the 10% of questions whose baseline probability sits closest to the threshold. On val that band holds 3,376 of the baseline's 4,609 errors (`results/band.json`).

The LLM is `gemini-3.5-flash-lite` (free tier, temperature 0, JSON schema output). Prompts live in `prompts/`, one file per version, and every answer is cached on disk under `cache/<model>/<prompt version>/<question id>.json`.

`find_similar(question, k)` returns the k most similar train questions with their labels, by TF-IDF cosine similarity. Val, dev and test are never indexed.

TBD: agent loop, escalation rule.

## Key decisions

TBD

## Error analysis

TBD: 30 errors from the chosen system, labeled by hand.

## Limitations

TBD

## How to run

```bash
conda env create -f environment.yml
conda activate moderation-agent
export GEMINI_API_KEY=...   # free tier key from Google AI Studio
# Accept the competition rules on Kaggle, then:
kaggle competitions download -c quora-insincere-questions-classification -f train.csv -p data/raw
unzip data/raw/train.csv.zip -d data/raw
```

TBD: one command to rebuild the results table from cached responses.

## What I decided vs. what Claude Code wrote

TBD
