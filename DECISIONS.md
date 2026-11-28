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
