"""Split train.csv into train / val / dev / test.

- test (2,000): touched once, at the end, for the final table.
- dev (500): the only place prompts are tuned.
- val (100,000): picks the baseline threshold and the LLM band. No LLM calls, so it can be big.
- train: everything else. The baseline learns from it and find_similar retrieves from it.
"""
import json
import re

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 2000
DEV_SIZE = 500
VAL_SIZE = 100_000


def normalize(text):
    # Two questions that differ only in case or punctuation count as the same question.
    text = re.sub(r'[^a-z0-9 ]', '', text.lower())
    return ' '.join(text.split())


def main():
    df = pd.read_csv('data/raw/train.csv')
    df['norm'] = df['question_text'].map(normalize)

    # A question with a near-duplicate anywhere in the file could leak its label through
    # find_similar, so dev and test only draw from questions that appear once.
    counts = df['norm'].value_counts()
    unique_mask = df['norm'].map(counts) == 1
    eligible = df[unique_mask]

    rest, test = train_test_split(eligible, test_size=TEST_SIZE, stratify=eligible['target'], random_state=SEED)
    _, dev = train_test_split(rest, test_size=DEV_SIZE, stratify=rest['target'], random_state=SEED)

    pool = df[~df['qid'].isin(set(test['qid']) | set(dev['qid']))]
    train, val = train_test_split(pool, test_size=VAL_SIZE, stratify=pool['target'], random_state=SEED)

    cols = ['qid', 'question_text', 'target']
    splits = {'train': train, 'val': val, 'dev': dev, 'test': test}
    for name, part in splits.items():
        part[cols].to_csv(f'data/splits/{name}.csv', index=False)

    dup_groups = df[~unique_mask].groupby('norm')['target']
    summary = {
        'rows_total': len(df),
        'positive_rate_total': round(df['target'].mean(), 4),
        'near_duplicate_rows': int((~unique_mask).sum()),
        'near_duplicate_groups': int(dup_groups.ngroups),
        'near_duplicate_groups_with_conflicting_labels': int((dup_groups.nunique() > 1).sum()),
        'splits': {
            name: {'rows': len(part), 'positives': int(part['target'].sum()), 'positive_rate': round(part['target'].mean(), 4)}
            for name, part in splits.items()
        },
    }
    with open('results/split_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
