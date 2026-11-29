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


def _frame():
    import pandas as pd
    return pd.DataFrame({
        'baseline_prob': [0.01, 0.2, 0.2, 0.4, 0.4, 0.95],
        'llm_label': [None, 'flag', 'flag', 'allow', None, None],
        'llm_confidence': [None, 0.95, 0.8, 0.9, None, None],
        'llm_error': [None, None, None, None, 'api_error: 503', None],
    })


def test_baseline_only_uses_the_threshold():
    from cascade import decide
    assert list(decide(_frame(), 0.3, 0.1, 0.8, use_llm=False)) == ['allow', 'allow', 'allow', 'flag', 'flag', 'flag']


def test_llm_overrides_inside_the_band_and_failures_keep_the_baseline():
    from cascade import decide
    assert list(decide(_frame(), 0.3, 0.1, 0.8)) == ['allow', 'flag', 'flag', 'allow', 'flag', 'flag']


def test_unsure_disagreements_and_failures_go_to_humans():
    from cascade import decide
    assert list(decide(_frame(), 0.3, 0.1, 0.8, use_humans=True)) == ['allow', 'flag', 'human_review', 'allow', 'human_review', 'flag']


def test_humans_count_as_correct():
    from cascade import resolved_labels
    assert list(resolved_labels(['flag', 'allow', 'human_review', 'human_review'], [0, 0, 1, 0])) == [1, 0, 1, 0]
