"""The cascade: which questions the baseline settles and which go to the LLM.

Capacity rule, fixed on val before any LLM run: the LLM sees 10% of traffic, the 5% of
questions just below the baseline threshold and the 5% just above it. Errors pile up
near the threshold, so that is where a second opinion pays off.
"""
import json

import numpy as np
import pandas as pd

LLM_SHARE = 0.10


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
