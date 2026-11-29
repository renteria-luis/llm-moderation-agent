import os

import pandas as pd
import pytest

from make_splits import normalize

pytestmark = pytest.mark.skipif(not os.path.exists('data/models/train_index.npz'), reason='index not built')


def test_index_holds_only_train():
    import retrieval
    retrieval.load()
    assert retrieval._matrix.shape[0] == len(pd.read_csv('data/splits/train.csv'))


def test_test_questions_never_come_back():
    import retrieval
    test = pd.read_csv('data/splits/test.csv').sample(50, random_state=0)
    for question in test['question_text']:
        returned = {normalize(ex['question']) for ex in retrieval.find_similar(question, k=5)}
        assert normalize(question) not in returned
