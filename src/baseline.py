"""Baseline: TF-IDF + logistic regression.

Fits on train, reports on val, and saves the model plus scores for val/dev/test.
Each run appends its config and val metrics to results/baseline_runs.jsonl.
"""
import json
import os
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

# Insincere questions are 6% of the data, so weight them up to stop the model from ignoring them.
CLASS_WEIGHT = 'balanced'
THRESHOLD = 0.5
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
    pred = (val['baseline_prob'] >= THRESHOLD).astype(int)
    run = {
        'class_weight': CLASS_WEIGHT,
        'threshold': THRESHOLD,
        'val_precision': round(precision_score(val['target'], pred), 4),
        'val_recall': round(recall_score(val['target'], pred), 4),
        'val_f1': round(f1_score(val['target'], pred), 4),
        'val_mean_prob': round(val['baseline_prob'].mean(), 4),
    }
    with open('results/baseline_runs.jsonl', 'a') as f:
        f.write(json.dumps(run) + '\n')
    print(run)


if __name__ == '__main__':
    main()
