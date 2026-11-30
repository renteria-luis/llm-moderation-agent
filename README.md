# llm-moderation-agent

A small moderation pipeline that labels each question `allow`, `flag` or `human_review`. A cheap classifier settles the clear cases, an LLM agent with two tools handles the uncertain ones, and whatever the agent cannot settle goes to a human-review queue.

Built over a weekend with Claude Code. See "What I decided vs. what Claude Code wrote" below.

## Results

2,000 test questions (124 insincere), the same ones for every row. Precision, recall and F1 are for the insincere class. The LLM only sees the 192 test questions (9.6%) in the uncertain band. Cost uses the Gemini paid list price, though the runs used the free tier. Latency is per question and leaves out rate-limit waits. LLM reliability is the share of LLM calls that returned a valid label.

| System | Precision | Recall | F1 (95% CI) | Cost / 1k questions | p50 latency | p95 latency | % to LLM | % to humans | LLM reliability |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (TF-IDF + logistic regression) | 0.576 | 0.669 | 0.619 (0.547-0.685) | $0.0000 | 0.2 ms | 0.3 ms | 0.0% | 0.0% | - |
| Cascade: baseline + LLM without tools | 0.702 | 0.702 | 0.702 (0.633-0.764) | $0.0196 | 0.2 ms | 660 ms | 9.6% | 0.0% | 99.5% |
| Cascade: baseline + agent with tools | 0.704 | 0.653 | 0.678 (0.605-0.743) | $0.0566 | 0.2 ms | 1,435 ms | 9.6% | 0.0% | 99.0% |
| Cascade: baseline + agent + human review | 0.782 | 0.782 | 0.782 (0.722-0.836) | $0.0566 | 0.2 ms | 1,435 ms | 9.6% | 2.8% | 99.0% |

Table from `results/results_table.md`, paired bootstrap from `results/results.json`.

- Sending the band to the LLM without tools lifts F1 from 0.619 to 0.702 for $0.0196 per 1,000 questions.
- The agent with tools did worse than the single prompt on test: -0.024 F1, 95% CI -0.061 to 0.012 (paired bootstrap). On dev it had been ahead, 0.650 to 0.615 on the band. With 19 dev positives that ranking didn't hold.
- Agent cascade minus baseline: +0.058 F1, 95% CI -0.006 to 0.124. 3.8% of resamples show no gain.
- The human-review row sends 56 questions (2.8% of traffic, 29% of the band) to a person and counts them as correct. That assumes reviewers always agree with the Kaggle label, so 0.782 is an upper bound.

### What if the operating point moved

![F1 on test as the LLM band and the human cutoff move](results/sensitivity.png)

Both settings were fixed before test; this sweep only shows what other settings would have given (`results/sensitivity.csv`). Each step of band width adds F1 for the single prompt, from 0.619 with no band to 0.702 at 10%. The agent curve stays below it at every width above zero. For humans, moving the cutoff from 0.80 to 0.85 takes the share sent to people from 0.55% to 2.8% and F1 from 0.700 to 0.782, because the model wrote 0.85 on so many answers. Above 0.85 the gains are small: 3.85% to humans for 0.792.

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

The agent (`src/agent.py`) is a plain loop: the model gets the question and two tool declarations, `get_policy()` and `find_similar(question, k)`. My code runs whatever tool it asks for, sends the result back, and stops when the model returns a JSON label, or after 4 calls. On test it averaged 2.17 calls per question.

A band question goes to a human when the agent disagrees with the baseline and its confidence is 0.85 or lower, or when the LLM call failed. The rule was picked on dev (`results/escalation_dev.json`) before the test run.

## Key decisions

TBD

## Error analysis

The full cascade (agent plus human review) made 54 automated errors on test: 25 decided by the agent (18 false positives, 7 false negatives) and 29 by the baseline (9 and 20). A random sample of 30 (15 from each, seed 42) got one cause each. Claude Code made the first pass on the causes; each has a one-line note in `results/error_causes.csv`, and the counts are in `results/error_analysis_summary.json`.

| Cause | Agent | Baseline | Total |
|---|---|---|---|
| label noise | 6 | 5 | 11 |
| policy ambiguity | 6 | 3 | 9 |
| model error | 1 | 5 | 6 |
| sarcasm or tone | 2 | 1 | 3 |
| missing context | 0 | 1 | 1 |

Label noise means the Kaggle label looks wrong under the policy: "What is the most fun part of abortion that Democrats enjoy?" is labeled sincere, and "Where can I find android app developers?" is labeled insincere. Policy ambiguity means a reasonable reviewer could go either way.

- The agent is stricter than the labelers. Most of its errors are false positives on loaded generalizations ("Why do Arabs in gulf countries hate Palestinians so much?"), and 6 of the 15 I read look mislabeled.
- It also applied the policy's "absurd premise" clause to honest ignorance: a question asking whether Britons hunt coyotes got flagged at confidence 0.95.
- Its one clear mistake was a misreading. It took "Are you a Holocaust denier?" as a question about its own views and allowed it.
- The baseline's mistakes are about words. It flagged a question asking whether a named person is gay at probability 0.991, and missed insults in rare words ("gobby", "putrid") or in a presupposition ("How do we teach Chinese what civilization is?").

With 11 of 30 errors looking mislabeled, the test labels cap what this test set can measure. Before comparing prompts again I would relabel the disputed test questions with two reviewers.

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
