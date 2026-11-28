import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from metrics import bootstrap_f1_ci, confusion, paired_bootstrap_f1_diff, precision_recall_f1


def test_confusion_counts():
    assert confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1]) == (2, 1, 1, 1)


def test_matches_sklearn_on_random_labels():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y_true = (rng.random(500) < 0.06).astype(int)
        y_pred = (rng.random(500) < 0.1).astype(int)
        p, r, f = precision_recall_f1(y_true, y_pred)
        assert np.isclose(p, precision_score(y_true, y_pred, zero_division=0))
        assert np.isclose(r, recall_score(y_true, y_pred, zero_division=0))
        assert np.isclose(f, f1_score(y_true, y_pred, zero_division=0))


def test_never_flagging_scores_zero():
    assert precision_recall_f1([1, 0, 0], [0, 0, 0]) == (0.0, 0.0, 0.0)


def test_accuracy_lies_on_imbalanced_data():
    # 94% accuracy from a model that never flags anything, and F1 says it's useless.
    y_true = [1] * 6 + [0] * 94
    y_pred = [0] * 100
    assert precision_recall_f1(y_true, y_pred)[2] == 0.0


def test_bootstrap_ci_contains_observed_f1():
    rng = np.random.default_rng(1)
    y_true = (rng.random(2000) < 0.06).astype(int)
    # A noisy model: right 80% of the time.
    y_pred = np.where(rng.random(2000) < 0.8, y_true, 1 - y_true)
    low, high = bootstrap_f1_ci(y_true, y_pred, n_boot=500)
    assert low < precision_recall_f1(y_true, y_pred)[2] < high


def test_paired_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(2)
    y_true = (rng.random(2000) < 0.06).astype(int)
    good = np.where(rng.random(2000) < 0.97, y_true, 1 - y_true)
    bad = np.where(rng.random(2000) < 0.85, y_true, 1 - y_true)
    diff, low, high, p = paired_bootstrap_f1_diff(y_true, good, bad, n_boot=500)
    assert diff > 0 and low > 0 and p < 0.05


def test_paired_bootstrap_of_a_model_against_itself_is_zero():
    y_true = np.array([1, 0, 0, 1, 0, 0, 0, 1])
    y_pred = np.array([1, 0, 1, 0, 0, 0, 0, 1])
    diff, low, high, _ = paired_bootstrap_f1_diff(y_true, y_pred, y_pred, n_boot=100)
    assert diff == low == high == 0.0
