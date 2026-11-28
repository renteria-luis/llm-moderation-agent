import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from metrics import confusion, precision_recall_f1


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
