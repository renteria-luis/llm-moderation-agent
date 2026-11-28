# Decisions

Each entry says what I picked, why, and what I turned down. Numbers come from `results/`.

## 1. Splits

Test has 2,000 questions (124 insincere) and dev has 500 (31 insincere). Prompts change only after looking at dev. Test runs once, for the final table.

I also cut a 100,000-question val set out of the training pool. The baseline threshold and the LLM band get picked there. That step needs no LLM calls, and 6,187 positives give a steadier threshold than the 31 in dev.

Dev and test only use questions whose normalized text appears once in the whole file. 505 rows have a near-duplicate and stay in train, so `find_similar` can't hand the agent a copy of a test question with its label attached. In 10 of those duplicate groups the copies have different labels, which is the first sign of label noise in this data.

I turned down a 1,000-question dev and a 3,000-question test. Both mean more LLM calls, and I'm running on the Gemini free tier.
