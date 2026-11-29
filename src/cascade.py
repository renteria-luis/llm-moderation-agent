"""The cascade: which questions the baseline settles, which go to the LLM, and which to humans.

1. Capacity rule, fixed on val before any LLM run: the LLM sees 10% of traffic, the 5% of
   questions just below the baseline threshold and the 5% just above it. Errors pile up
   near the threshold, so that is where a second opinion pays off.
2. Escalation rule, fixed on dev: a band question goes to a human when the LLM disagrees
   with the baseline and its confidence is 0.85 or lower, or when the LLM call failed.
"""
import json

import numpy as np
import pandas as pd

LLM_SHARE = 0.10
# LLM confidence only took values from 0.8 to 1.0 on dev, so on its own it barely separates
# right from wrong answers. Disagreement with the baseline is the second signal.
HUMAN_CONFIDENCE_CUTOFF = 0.85


def band_limits(probs, threshold, share=LLM_SHARE):
    probs = np.asarray(probs)
    k = int(share / 2 * len(probs))
    below = np.sort(probs[probs < threshold])[::-1]
    above = np.sort(probs[probs >= threshold])
    lo = float(below[k - 1])
    hi = float(above[min(k, len(above)) - 1])
    return lo, hi


def in_band(probs, lo, hi):
    probs = np.asarray(probs)
    return (probs >= lo) & (probs <= hi)


def decide(df, threshold, lo, hi, use_llm=True, use_humans=False, cutoff=HUMAN_CONFIDENCE_CUTOFF):
    """Final decision per question: 'allow', 'flag' or 'human_review'.

    df needs baseline_prob, and llm_label / llm_confidence / llm_error for band questions.
    """
    baseline = np.where(df['baseline_prob'] >= threshold, 'flag', 'allow')
    # object dtype: np.where makes a 5-character string array ('allow'), which silently cut
    # 'human_review' down to 'human'.
    decision = baseline.astype(object)
    if not use_llm:
        return decision
    band = in_band(df['baseline_prob'], lo, hi)
    answered = band & df['llm_error'].isna().to_numpy() & df['llm_label'].notna().to_numpy()
    decision[answered] = df['llm_label'].to_numpy()[answered]
    if use_humans:
        disagrees = answered & (df['llm_label'].to_numpy() != baseline)
        unsure = answered & (df['llm_confidence'].fillna(1.0).to_numpy() <= cutoff)
        failed = band & ~answered
        decision[(disagrees & unsure) | failed] = 'human_review'
    # Without a human queue, a failed LLM call keeps the baseline's decision.
    return decision


def resolved_labels(decision, target):
    """0/1 predictions for scoring. Questions sent to humans count as decided correctly,
    which assumes reviewers agree with the dataset label."""
    decision = np.asarray(decision)
    target = np.asarray(target)
    return np.where(decision == 'human_review', target, (decision == 'flag').astype(int))


def main():
    with open('results/baseline.json') as f:
        threshold = json.load(f)['threshold']
    val = pd.read_csv('data/models/scores_val.csv')
    lo, hi = band_limits(val['baseline_prob'], threshold)
    mask = in_band(val['baseline_prob'], lo, hi)
    pred = (val['baseline_prob'] >= threshold).astype(int)
    errors = pred != val['target']
    band = {
        'llm_share': LLM_SHARE,
        'threshold': threshold,
        'lo': round(lo, 4),
        'hi': round(hi, 4),
        'val_share_in_band': round(float(mask.mean()), 4),
        'val_positive_rate_in_band': round(float(val['target'][mask].mean()), 4),
        'val_baseline_errors': int(errors.sum()),
        'val_baseline_errors_in_band': int(errors[mask].sum()),
    }
    with open('results/band.json', 'w') as f:
        json.dump(band, f, indent=2)
    print(band)


if __name__ == '__main__':
    main()
