import numpy as np

from cascade import band_limits, in_band


def test_band_takes_the_requested_share_around_the_threshold():
    probs = np.random.default_rng(0).random(10_000)
    lo, hi = band_limits(probs, threshold=0.5, share=0.10)
    assert lo < 0.5 <= hi
    assert abs(in_band(probs, lo, hi).mean() - 0.10) < 0.002


def test_band_stops_at_the_top_when_few_scores_are_above_threshold():
    probs = np.array([0.1] * 95 + [0.9] * 5)
    lo, hi = band_limits(probs, threshold=0.5, share=0.20)
    assert hi == 0.9
