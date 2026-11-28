"""Precision, recall and F1 for the insincere class (label 1), from a confusion matrix."""
import numpy as np


def confusion(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tp, fp, fn, tn


def precision_recall_f1(y_true, y_pred):
    tp, fp, fn, _ = confusion(y_true, y_pred)
    # 0/0 counts as 0, same as scikit-learn with zero_division=0: a model that never flags scores 0.
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def bootstrap_f1_ci(y_true, y_pred, n_boot=2000, seed=42):
    """95% CI for F1: resample questions with replacement and look at the spread of F1."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        f1s.append(precision_recall_f1(y_true[idx], y_pred[idx])[2])
    low, high = np.percentile(f1s, [2.5, 97.5])
    return float(low), float(high)


def paired_bootstrap_f1_diff(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    """F1(a) - F1(b) with a 95% CI.

    Both systems get scored on the same resampled questions, so a sample full of easy
    questions lifts both and cancels out. That makes the difference much tighter than
    comparing two separate CIs.
    """
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(precision_recall_f1(y_true[idx], pred_a[idx])[2] - precision_recall_f1(y_true[idx], pred_b[idx])[2])
    diffs = np.array(diffs)
    observed = precision_recall_f1(y_true, pred_a)[2] - precision_recall_f1(y_true, pred_b)[2]
    low, high = np.percentile(diffs, [2.5, 97.5])
    # Share of resamples where a is not better than b: a rough one-sided p-value.
    p_not_better = float((diffs <= 0).mean())
    return float(observed), float(low), float(high), p_not_better
