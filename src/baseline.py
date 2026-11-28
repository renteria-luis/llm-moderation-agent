"""Baseline: TF-IDF + logistic regression.

Fits on train, reports on val, and saves the model plus scores for val/dev/test.
Each run appends its config and val metrics to results/baseline_runs.jsonl.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from metrics import precision_recall_f1

# No class weights: they push every probability up (mean 0.137 on val against a 0.062 base rate),
# and the cascade needs the probability to mean "chance this is insincere". The imbalance is
# handled by picking the threshold on val instead of using 0.5.
CLASS_WEIGHT = None
MODEL_PATH = 'data/models/baseline.joblib'


def train():
    df = pd.read_csv('data/splits/train.csv')
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True)
    X = vectorizer.fit_transform(df['question_text'])
    clf = LogisticRegression(C=4.0, class_weight=CLASS_WEIGHT, solver='liblinear', max_iter=1000)
    clf.fit(X, df['target'])
    return vectorizer, clf


def score(vectorizer, clf, texts):
    return clf.predict_proba(vectorizer.transform(texts))[:, 1]


def best_threshold(y_true, probs):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [precision_recall_f1(y_true, (probs >= t).astype(int))[2] for t in grid]
    return float(grid[int(np.argmax(f1s))])


def main():
    os.makedirs('data/models', exist_ok=True)
    start = time.time()
    vectorizer, clf = train()
    joblib.dump((vectorizer, clf), MODEL_PATH)
    print(f'trained in {time.time() - start:.0f}s')

    for split in ['val', 'dev', 'test']:
        df = pd.read_csv(f'data/splits/{split}.csv')
        df['baseline_prob'] = score(vectorizer, clf, df['question_text'])
        df[['qid', 'target', 'baseline_prob']].to_csv(f'data/models/scores_{split}.csv', index=False)

    val = pd.read_csv('data/models/scores_val.csv')
    threshold = best_threshold(val['target'], val['baseline_prob'])
    precision, recall, f1 = precision_recall_f1(val['target'], (val['baseline_prob'] >= threshold).astype(int))
    run = {
        'class_weight': CLASS_WEIGHT,
        'threshold': threshold,
        'val_precision': round(precision, 4),
        'val_recall': round(recall, 4),
        'val_f1': round(f1, 4),
        'val_mean_prob': round(float(val['baseline_prob'].mean()), 4),
    }
    with open('results/baseline_runs.jsonl', 'a') as f:
        f.write(json.dumps(run) + '\n')
    # The cascade reads the threshold from here.
    with open('results/baseline.json', 'w') as f:
        json.dump(run, f, indent=2)
    print(run)


if __name__ == '__main__':
    main()
