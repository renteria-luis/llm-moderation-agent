"""Send the band questions of one split to one LLM variant.

Usage: python src/run_llm.py <split> <prompt_version>
Example: python src/run_llm.py dev no_tools_v1

Answers land in cache/, so an interrupted run picks up where it stopped.
"""
import json
import sys

import numpy as np
import pandas as pd

from agent import classify_agent
from cascade import in_band
from llm import QuotaExhausted, cached, classify_no_tools, cost_per_1000
from metrics import precision_recall_f1

VARIANTS = {'no_tools': classify_no_tools, 'agent': classify_agent}


def band_questions(split):
    with open('results/band.json') as f:
        band = json.load(f)
    df = pd.read_csv(f'data/splits/{split}.csv').merge(pd.read_csv(f'data/models/scores_{split}.csv')[['qid', 'baseline_prob']], on='qid')
    return df[in_band(df['baseline_prob'], band['lo'], band['hi'])].reset_index(drop=True)


def classifier_for(prompt_version):
    variant = prompt_version.rsplit('_v', 1)[0]
    return VARIANTS[variant]


def run(split, prompt_version):
    df = band_questions(split)
    classify = classifier_for(prompt_version)
    records = []
    for i, row in df.iterrows():
        try:
            record = cached(prompt_version, row['qid'], lambda: classify(row['question_text'], prompt_version))
        except QuotaExhausted as e:
            print(f'stopped at {i}/{len(df)}: daily quota used up. Rerun tomorrow to resume.\n{e}')
            sys.exit(1)
        records.append(record)
        if (i + 1) % 25 == 0:
            print(f'{i + 1}/{len(df)}')
    return df.join(pd.DataFrame(records))


def summarize(df):
    ok = df['error'].isna()
    pred = (df['label'] == 'flag').astype(int)
    precision, recall, f1 = precision_recall_f1(df['target'], pred)
    return {
        'questions': len(df),
        'positives': int(df['target'].sum()),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'failed_or_invalid': int((~ok).sum()),
        'p50_latency_s': round(float(np.percentile(df['latency_s'], 50)), 3),
        'p95_latency_s': round(float(np.percentile(df['latency_s'], 95)), 3),
        'avg_api_calls': round(float(df['api_calls'].mean()), 2),
        'cost_per_1000_llm_questions_usd': round(cost_per_1000(df['input_tokens'].sum(), df['output_tokens'].sum(), len(df)), 4),
    }


if __name__ == '__main__':
    split, prompt_version = sys.argv[1], sys.argv[2]
    result = run(split, prompt_version)
    summary = summarize(result)
    print(json.dumps(summary, indent=2))
    if split == 'dev':
        with open(f'results/dev_{prompt_version}.json', 'w') as f:
            json.dump(summary, f, indent=2)
