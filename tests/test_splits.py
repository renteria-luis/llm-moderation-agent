import os

import pandas as pd
import pytest

from make_splits import normalize

SPLITS_DIR = 'data/splits'


def test_normalize_ignores_case_and_punctuation():
    assert normalize('Why is  the sky BLUE?') == normalize('why is the sky blue')


@pytest.mark.skipif(not os.path.exists(f'{SPLITS_DIR}/test.csv'), reason='splits not built')
def test_no_question_crosses_splits():
    parts = {name: pd.read_csv(f'{SPLITS_DIR}/{name}.csv') for name in ['train', 'val', 'dev', 'test']}
    for held_out in ['dev', 'test']:
        held = set(parts[held_out]['question_text'].map(normalize))
        for other in parts:
            if other != held_out:
                other_norm = set(parts[other]['question_text'].map(normalize))
                assert not held & other_norm, f'{held_out} overlaps {other}'


@pytest.mark.skipif(not os.path.exists(f'{SPLITS_DIR}/test.csv'), reason='splits not built')
def test_splits_keep_class_balance():
    rates = [pd.read_csv(f'{SPLITS_DIR}/{name}.csv')['target'].mean() for name in ['train', 'val', 'dev', 'test']]
    assert max(rates) - min(rates) < 0.005
