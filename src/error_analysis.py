"""Error analysis for the full cascade (baseline + agent + human review).

python src/error_analysis.py sample    -> results/error_sample.csv, 30 errors to read
python src/error_analysis.py summary   -> counts causes from results/error_causes.csv

A cause is assigned by reading each question; error_causes.csv holds those labels.
"""
import json
import sys

import pandas as pd

from evaluate import AGENT
from llm import MODEL

CAUSES = ['label noise', 'policy ambiguity', 'missing context', 'sarcasm or tone', 'model error']


def automated_errors():
    """Every test question the full cascade decided without a human and got wrong."""
    preds = pd.read_csv('results/test_predictions.csv')
    test = pd.read_csv('data/splits/test.csv')[['qid', 'question_text']]
    df = preds.merge(test, on='qid')
    decided = df[df['cascade_agent_humans'] != 'human_review'].copy()
    decided['pred'] = (decided['cascade_agent_humans'] == 'flag').astype(int)
    errors = decided[decided['pred'] != decided['target']].copy()
    errors['error_type'] = errors['target'].map({1: 'missed insincere (FN)', 0: 'flagged sincere (FP)'})
    errors['decided_by'] = errors['agent_confidence'].notna().map({True: 'agent', False: 'baseline'})
    return errors


def sample(n=30, seed=42):
    errors = automated_errors()
    # Half from each decider when possible, so baseline mistakes far from the threshold show up too.
    per_side = n // 2
    picked = pd.concat([
        g.sample(min(len(g), per_side), random_state=seed) for _, g in errors.groupby('decided_by')
    ])
    if len(picked) < n:
        rest = errors.drop(picked.index)
        picked = pd.concat([picked, rest.sample(min(len(rest), n - len(picked)), random_state=seed)])
    reasons = []
    for qid, by in zip(picked['qid'], picked['decided_by']):
        if by == 'agent':
            with open(f'cache/{MODEL}/{AGENT}/{qid}.json') as f:
                reasons.append(json.load(f)['reason'])
        else:
            reasons.append('')
    picked['agent_reason'] = reasons
    cols = ['qid', 'question_text', 'target', 'error_type', 'decided_by', 'baseline_prob', 'agent_confidence', 'agent_reason']
    picked[cols].sort_values(['decided_by', 'error_type']).to_csv('results/error_sample.csv', index=False)
    print(f'{len(errors)} automated errors on test; wrote {len(picked)} to results/error_sample.csv')
    print(errors.groupby(['decided_by', 'error_type']).size().to_string())


def summary():
    causes = pd.read_csv('results/error_causes.csv')
    assert set(causes['cause']) <= set(CAUSES), set(causes['cause']) - set(CAUSES)
    sample_df = pd.read_csv('results/error_sample.csv').merge(causes, on='qid')
    errors = automated_errors()
    counts = {
        'automated_errors_on_test': len(errors),
        'automated_errors_by_decider_and_type': {f'{d} / {t}': int(v) for (d, t), v in errors.groupby(['decided_by', 'error_type']).size().items()},
        'errors_labeled': len(sample_df),
        'by_cause': sample_df['cause'].value_counts().to_dict(),
        'by_cause_and_decider': {f'{d} / {c}': int(v) for (d, c), v in sample_df.groupby(['decided_by', 'cause']).size().items()},
    }
    with open('results/error_analysis_summary.json', 'w') as f:
        json.dump(counts, f, indent=2)
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    {'sample': sample, 'summary': summary}[sys.argv[1]]()
