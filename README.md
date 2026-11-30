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

An insincere question is one asked to make a statement rather than to get an answer: it insults a group, pushes a false premise, or is there to provoke. In the Kaggle Quora data, 6.19% of questions are labeled that way.

An LLM on every question costs money and time (the agent's p95 latency here is 1.4 seconds), and its answers still need a person when it isn't sure. So the pipeline is a cascade. A TF-IDF model scores every question in under a millisecond. Only the 10% it is least sure about go to the LLM, and only the LLM answers that look shaky go to a person.

I wanted numbers for each layer on one test set: how much F1 the LLM adds, what that costs per 1,000 questions, how slow it gets, how often calls fail, and how much work lands on reviewers. I also wanted to know whether giving the LLM tools (the policy text and similar labeled examples) beats a single prompt that already has the policy pasted in. On this test set it didn't.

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

Full reasoning and the numbers behind each one are in [DECISIONS.md](DECISIONS.md).

- The baseline threshold is picked on val, with no class weights. The default 0.5 with balanced weights got F1 0.598 on val; the tuned unweighted model gets 0.650, and its average probability (0.062) matches the base rate, which the cascade relies on.
- The LLM band is a capacity rule: 10% of traffic, fixed on val before any LLM call.
- The human rule (agent disagrees with the baseline and confidence <= 0.85) was picked on dev. The model's confidence only took six values there, so a confidence cutoff alone didn't work.
- `find_similar` is TF-IDF over train only, and dev and test exclude any question with a near-duplicate.
- No second prompt version. Dev has 19 positives in the band, and several of the agent's dev errors look mislabeled.
- Gemini 3.5 Flash-Lite on the free tier, with cost reported at the paid list price.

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

- The agent is stricter than the labelers. Most of its errors are false positives on loaded generalizations ("Why do Arabs in gulf countries hate Palestinians so much?"), and 6 of the 15 in the sample look mislabeled.
- It also applied the policy's "absurd premise" clause to honest ignorance: a question asking whether Britons hunt coyotes got flagged at confidence 0.95.
- Its one clear mistake was a misreading. It took "Are you a Holocaust denier?" as a question about its own views and allowed it.
- The baseline's mistakes are about words. It flagged a question asking whether a named person is gay at probability 0.991, and missed insults in rare words ("gobby", "putrid") or in a presupposition ("How do we teach Chinese what civilization is?").

With 11 of 30 errors looking mislabeled, the test labels cap what this test set can measure. Before comparing prompts again I would relabel the disputed test questions with two reviewers.

## Limitations

- No row for the LLM on all 2,000 test questions. The free tier caps daily requests per model, so the LLM only ran on the 192 band questions, and the LLM rows are cascades. The agent run on test hit that cap at question 61 and finished the next day from the cache.
- Dev is small: 31 positives, 19 of them in the band. It ranked the agent above the single prompt and test reversed that, though neither split can separate the two.
- The human-review row counts every escalated question as correct, so 0.782 is an upper bound.
- The 30 error causes come from one first pass by Claude Code, with no second annotator.
- Kaggle labels are noisy: 10 near-duplicate groups have conflicting labels, and 11 of the 30 sampled errors look mislabeled.
- Cost is the paid list price applied to measured tokens; the runs themselves were free, and prices change. Latency leaves out rate-limit waits and retries. The baseline latency is re-measured on a laptop CPU each time `evaluate.py` runs.
- Retrieval is lexical. For "Why are all politicians liars?" one neighbor was "Are all ISTJs Typophobic?", matched on "are all".
- One model, one prompt version per system, temperature 0, one run each. There is no measure of run-to-run variation.
- Offline only. Nothing here was tested on live traffic.

## How to run

```bash
conda env create -f environment.yml
conda activate moderation-agent
export GEMINI_API_KEY=...   # free tier key from Google AI Studio
# Accept the competition rules on Kaggle, then:
kaggle competitions download -c quora-insincere-questions-classification -f train.csv -p data/raw
unzip data/raw/train.csv.zip -d data/raw
```

Then, from the repo root:

```bash
python src/make_splits.py            # data/splits/, results/split_summary.json
python src/baseline.py               # fit, pick threshold on val, score val/dev/test
python src/cascade.py                # LLM band on val -> results/band.json
python src/retrieval.py              # find_similar index over train
python src/run_llm.py dev no_tools_v1
python src/run_llm.py dev agent_v1
python src/run_llm.py test no_tools_v1
python src/run_llm.py test agent_v1  # 192 questions at about 2 calls each; may span two free-tier days
python src/evaluate.py               # rebuilds every table from the cache, no API calls
python src/sensitivity.py
python src/error_analysis.py sample  # then write results/error_causes.csv
python src/error_analysis.py summary
pytest
```

`run_llm.py` reads every answer it already has from `cache/`, so an interrupted run picks up where it stopped. Once the cache is full, `python src/evaluate.py` alone rebuilds the results table.

## What I decided vs. what Claude Code wrote

I set the scope and the rules before any code: the task and the three labels, the systems to compare, the table columns, that the operating point is fixed before test, that systems are compared with a paired bootstrap, a budget of zero (free tier only), and colorblind-safe charts.

Claude Code wrote the code and the tests, ran the experiments, and made the choices inside those rules: the val split, dropping class weights, the 10% band, the human-review rule, stopping at one prompt version. DECISIONS.md has the numbers behind each one. It also made the first pass on the 30 error causes and drafted these docs.
