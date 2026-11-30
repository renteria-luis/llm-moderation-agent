# Decisions

Each entry says what I picked, why, and what I turned down. Numbers come from `results/`.

## 1. Splits

Test has 2,000 questions (124 insincere) and dev has 500 (31 insincere). Prompts change only after looking at dev. Test runs once, for the final table.

I also cut a 100,000-question val set out of the training pool. The baseline threshold and the LLM band get picked there. That step needs no LLM calls, and 6,187 positives give a steadier threshold than the 31 in dev.

Dev and test only use questions whose normalized text appears once in the whole file. 505 rows have a near-duplicate and stay in train, so `find_similar` can't hand the agent a copy of a test question with its label attached. In 10 of those duplicate groups the copies have different labels, which is the first sign of label noise in this data.

I turned down a 1,000-question dev and a 3,000-question test. Both mean more LLM calls, and I'm running on the Gemini free tier.

## 2. Baseline imbalance handling

My first baseline used `class_weight='balanced'` and the default 0.5 threshold. On val it got recall 0.833 but precision 0.466, F1 0.598. The 0.5 threshold was the problem: moving it to 0.79 (best F1 on val) raised F1 to 0.640.

The class weights also distorted the probabilities. Their average on val was 0.137 while only 6.19% of questions are insincere. Without weights the average is 0.062, right on the base rate, and F1 at the best threshold (0.28) is 0.650. The cascade sends questions to the LLM based on this probability, so I kept the unweighted model and handle the imbalance with the threshold alone. All three runs are in `results/baseline_runs.jsonl`.

## 3. Which questions the LLM sees

The LLM gets 10% of traffic: the 5% of questions just below the baseline threshold and the 5% just above it. On val that band runs from probability 0.103 to 0.791, and 37.6% of the questions inside it are insincere against 6.19% overall. It holds 3,376 of the baseline's 4,609 val errors (`results/band.json`).

I fixed this rule on val before any LLM call, so test never influenced it. A capacity rule matches how a real team would set it: you know how many LLM calls you can pay for before you know how well they'll do. It also kept me inside the free tier.

I turned down sending every question to the LLM. That would be about 10 times the calls, and the baseline already gets most questions right far from the threshold.

## 4. Model and the single-prompt LLM

I used `gemini-3.5-flash-lite` on the Gemini API free tier, at temperature 0, with a JSON schema that forces `label` (`flag` or `allow`), `confidence` and `reason`. I had no budget for a paid API. Flash-Lite is the cheapest Gemini model that supports both tool calling and schema output, and it answered in about 0.7 s. `gemma-4-26b-a4b-it` returned 503 (overloaded) when I tried it. Thinking stays off: at `thinking_level='low'` a one-line answer cost 245 extra tokens.

The single-prompt version gets the full policy pasted into its prompt (`prompts/no_tools_v1.txt`). That keeps the comparison with the agent fair, since the agent only gains the examples from `find_similar`.

On the 47 dev questions inside the band (19 insincere), prompt v1 got precision 0.600, recall 0.632, F1 0.615, with no failed calls. The baseline on those same 47 questions gets F1 0.653, so the LLM alone doesn't beat it yet (`results/dev_no_tools_v1.json`). With 19 positives that gap is a couple of questions.

Cost is reported at the paid list price ($0.30 per million input tokens, $2.50 per million output) from measured token counts: $0.21 per 1,000 questions sent to the LLM.

## 5. Retrieval for find_similar

`find_similar` uses TF-IDF cosine similarity over the 1.2M train questions, reusing the baseline's vectorizer. The index builds in under 30 seconds on CPU and needs no extra model. I passed on a sentence-embedding model because embedding 1.2M questions on a laptop CPU didn't fit the weekend.

The cost shows up in the neighbors. TF-IDF matches words, not meaning: for "Why are all politicians liars?" one of the five neighbors was "Are all ISTJs Typophobic?", matched on "are all".

Only train is indexed. `tests/test_retrieval.py` checks that the index has exactly as many rows as train and that 50 test questions never get themselves back.

## 6. The agent loop

The agent is a hand-written loop in `src/agent.py`: call the model with both tool declarations, run whatever tools it asks for, send the results back, and stop when it returns the JSON label (at most 4 calls). No framework, so every API call gets counted.

On the 47 dev band questions, agent v1 got precision 0.619, recall 0.684, F1 0.650, against 0.615 for the single prompt and 0.653 for the baseline. It made 2.26 API calls per question on average, p50 latency 1.42 s, and $0.61 per 1,000 questions at list price, about three times the single prompt (`results/dev_agent_v1.json`).

I didn't write a v2 prompt. Of the 14 dev questions the agent got wrong, several look mislabeled to me: "Does Maxine Waters deserve the death threats she is getting?" and "Why did the India terrorist regime kidnapped a Pakistan citizen...?" are labeled sincere. Tuning a prompt to flip two or three of 19 positives would be fitting noise in dev.

## 7. When a question goes to a human

A band question goes to a human reviewer when the agent disagrees with the baseline and its confidence is 0.85 or lower. A failed LLM call also goes to a human. I picked the rule on the 47 dev band questions (`results/escalation_dev.json`):

| Rule | Sent to humans | Agent errors caught (of 14) |
|---|---|---|
| confidence <= 0.85 | 22 | 9 |
| confidence < 0.85 | 4 | 2 |
| disagrees with baseline | 21 | 9 |
| disagrees and confidence <= 0.85 | 12 | 7 |
| disagrees and confidence <= 0.9 | 16 | 8 |

The model's confidence only took six values on dev, from 0.8 to 1.0, and 18 of 47 answers said 0.85. A cutoff on confidence alone either sends almost nothing or almost half the band. Two different models disagreeing is a better hint that a question is hard, and combining both catches half the errors while sending about a quarter of the band.

For scoring, a question sent to a human counts as decided correctly. That assumes reviewers agree with the Kaggle label, which the dev errors already put in doubt, so the human-review row is an upper bound.

## 8. The test run

Test ran once, with the band from val and the human rule from dev already fixed. Full table in `results/results_table.md`.

With the single prompt, the cascade reached F1 0.702 against 0.619 for the baseline alone. The agent with tools reached 0.678, below the single prompt. The paired bootstrap puts agent minus single prompt at -0.024 (95% CI -0.061 to 0.012), so test can't separate them either way. On dev the order was the reverse (0.650 vs 0.615 on the band), and I had picked the agent for the human-review row based on that. 19 dev positives were too few to rank two prompts that close.

I kept the agent in the human-review row anyway. Switching to the single prompt after seeing test would be picking the system on test.

Both runs on the 192 band questions finished with 1 failed call for the single prompt and 2 for the agent. The agent run hit the free tier's daily request cap (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`) at question 61 on Sunday morning. The cache kept those 61 answers, and the rest ran after the reset at midnight Pacific.

Per-question files (`results/test_predictions.csv`, `results/error_sample.csv`) stay out of git because they carry Kaggle labels or question text. `python src/evaluate.py` and `python src/error_analysis.py sample` rebuild them from the local data and cache.

## 9. Error analysis

I sampled 30 of the full cascade's 54 automated test errors: 15 decided by the agent and 15 by the baseline, so each layer gets the same number of reads. Each question got one cause:

- label noise: the Kaggle label looks wrong under `prompts/policy.md`
- policy ambiguity: either label is defensible
- missing context: the answer depends on a fact the text doesn't give
- sarcasm or tone: the insincerity is in how it's said, not in the words
- model error: the label looks right and the system should have gotten it

Claude Code made the first pass. The counts: 11 label noise, 9 policy ambiguity, 6 model error, 3 sarcasm or tone, 1 missing context (`results/error_analysis_summary.json`). Only 6 of the 30 are clear system mistakes, and 5 of those are the baseline's.

What I'd change next, in this order:

1. Relabel the disputed test questions with two reviewers. Until then, a better prompt and a lucky one look the same on this test set.
2. Narrow the "isn't grounded in reality" line in the policy. The agent used it to flag honest ignorance, like asking whether Britons hunt coyotes. That would be prompt v2, checked on a fresh, larger dev set.
3. Give the baseline character n-grams or a small embedding model. It misses insults in rare words ("gobby", "putrid") that word TF-IDF has little data on.
