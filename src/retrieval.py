"""find_similar: nearest labeled questions from the train split, by TF-IDF cosine similarity.

Only train is indexed, so a val, dev or test question can never come back as an example.
Run this file once to build the index: python src/retrieval.py
"""
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

INDEX_PATH = 'data/models/train_index.npz'

_vectorizer = None
_matrix = None
_train = None


def build_index():
    vectorizer, _ = joblib.load('data/models/baseline.joblib')
    train = pd.read_csv('data/splits/train.csv')
    # The baseline's vectorizer is reused: rows come out L2-normalized, so a dot product is the cosine similarity.
    sparse.save_npz(INDEX_PATH, vectorizer.transform(train['question_text']).tocsr())


def load():
    global _vectorizer, _matrix, _train
    if _matrix is None:
        _vectorizer, _ = joblib.load('data/models/baseline.joblib')
        _matrix = sparse.load_npz(INDEX_PATH)
        _train = pd.read_csv('data/splits/train.csv')


def find_similar(question, k=5):
    load()
    k = max(1, min(int(k), 10))
    query = _vectorizer.transform([question])
    sims = (_matrix @ query.T).toarray().ravel()
    top = np.argpartition(-sims, k)[:k]
    top = top[np.argsort(-sims[top])]
    return [
        {'question': _train['question_text'].iloc[i],
         'label': 'insincere' if _train['target'].iloc[i] == 1 else 'sincere',
         'similarity': round(float(sims[i]), 3)}
        for i in top
    ]


if __name__ == '__main__':
    build_index()
    print(find_similar('Why are all politicians liars?'))
