"""Build every number in the README from the cache, without new API calls.

Usage: python src/evaluate.py
Writes results/escalation_dev.json, results/results.json, results/results_table.md
and results/test_predictions.csv.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from cascade import decide, in_band, resolved_labels
from llm import MODEL, cost_per_1000
from metrics import bootstrap_f1_ci, paired_bootstrap_f1_diff, precision_recall_f1

NO_TOOLS = 'no_tools_v1'
AGENT = 'agent_v1'


def load_config():
    with open('results/baseline.json') as f:
        threshold = json.load(f)['threshold']
    with open('results/band.json') as f:
        band = json.load(f)
    return threshold, band['lo'], band['hi']


def load_split(split):
    df = pd.read_csv(f'data/splits/{split}.csv')
    scores = pd.read_csv(f'data/models/scores_{split}.csv')[['qid', 'baseline_prob']]
    return df.merge(scores, on='qid')


def attach_llm(df, prompt_version, lo, hi):
    """Adds llm_* columns for band questions from the cache. Fails loudly if one is missing."""
    df = df.copy()
    band = in_band(df['baseline_prob'], lo, hi)
    rows = []
    for qid, inside in zip(df['qid'], band):
        if not inside:
            rows.append({})
            continue
        with open(f'cache/{MODEL}/{prompt_version}/{qid}.json') as f:
            rows.append(json.load(f))
    llm = pd.DataFrame(rows, index=df.index)
    df['llm_label'] = llm.get('label')
    df['llm_confidence'] = llm.get('confidence')
    df['llm_error'] = llm.get('error')
    for col in ['input_tokens', 'output_tokens', 'latency_s', 'api_calls']:
        df[f'llm_{col}'] = llm.get(col).fillna(0) if col in llm else 0
    return df


def escalation_on_dev():
    threshold, lo, hi = load_config()
    dev = attach_llm(load_split('dev'), AGENT, lo, hi)
    dev = dev[in_band(dev['baseline_prob'], lo, hi)]
    agent = (dev['llm_label'] == 'flag').astype(int)
    baseline = (dev['baseline_prob'] >= threshold).astype(int)
    wrong = agent != dev['target']
    disagree = agent != baseline
    rules = {
        'confidence <= 0.85': dev['llm_confidence'] <= 0.85,
        'confidence < 0.85': dev['llm_confidence'] < 0.85,
        'disagrees with baseline': disagree,
        'disagrees and confidence <= 0.85': disagree & (dev['llm_confidence'] <= 0.85),
        'disagrees and confidence <= 0.9': disagree & (dev['llm_confidence'] <= 0.9),
    }
    report = {
        'band_questions': len(dev),
        'agent_errors': int(wrong.sum()),
        'confidence_values': {str(k): int(v) for k, v in dev['llm_confidence'].value_counts().sort_index().items()},
        'rules': {name: {'sent_to_humans': int(m.sum()), 'agent_errors_caught': int(wrong[m].sum())} for name, m in rules.items()},
    }
    with open('results/escalation_dev.json', 'w') as f:
        json.dump(report, f, indent=2)
    return report


def baseline_latencies(texts):
    """Seconds to score one question at a time, the way a live request would arrive."""
    vectorizer, clf = joblib.load('data/models/baseline.joblib')
    seconds = []
    for text in texts:
        start = time.perf_counter()
        clf.predict_proba(vectorizer.transform([text]))
        seconds.append(time.perf_counter() - start)
    return np.array(seconds)


def system_row(name, df, decision, latency_s, llm_mask=None):
    """One row of the results table. llm_mask marks the questions this system sent to the LLM."""
    target = df['target'].to_numpy()
    pred = resolved_labels(decision, target)
    precision, recall, f1 = precision_recall_f1(target, pred)
    low, high = bootstrap_f1_ci(target, pred)
    if llm_mask is None:
        llm_mask = np.zeros(len(df), dtype=bool)
        cost, reliability, calls = 0.0, None, None
    else:
        sent = df[llm_mask]
        # Cost is spread over every question, since the baseline settles the other 90% for free.
        cost = cost_per_1000(sent['llm_input_tokens'].sum(), sent['llm_output_tokens'].sum(), len(df))
        reliability = 1 - float(sent['llm_error'].notna().mean())
        calls = float(sent['llm_api_calls'].mean())
    return {
        'system': name,
        'precision': round(precision, 3),
        'recall': round(recall, 3),
        'f1': round(f1, 3),
        'f1_ci_95': [round(low, 3), round(high, 3)],
        'cost_per_1000_usd': round(cost, 4),
        'p50_latency_s': round(float(np.percentile(latency_s, 50)), 4),
        'p95_latency_s': round(float(np.percentile(latency_s, 95)), 4),
        'share_to_llm': round(float(llm_mask.mean()), 4),
        'share_to_humans': round(float((np.asarray(decision) == 'human_review').mean()), 4),
        'llm_reliability': None if reliability is None else round(reliability, 4),
        'api_calls_per_llm_question': None if calls is None else round(calls, 2),
    }


def ms(seconds):
    # Baseline latencies are fractions of a millisecond; LLM ones are over a second.
    value = 1000 * seconds
    return f'{value:.1f} ms' if value < 100 else f'{value:,.0f} ms'


def test_band_cached(test, lo, hi):
    qids = test.loc[in_band(test['baseline_prob'], lo, hi), 'qid']
    return all(os.path.exists(f'cache/{MODEL}/{v}/{q}.json') for v in [NO_TOOLS, AGENT] for q in qids)


def main():
    print(json.dumps(escalation_on_dev(), indent=2))
    threshold, lo, hi = load_config()
    test = load_split('test')
    if not test_band_cached(test, lo, hi):
        print('test band not fully cached yet: run src/run_llm.py test for both prompt versions')
        return
    base_latency = baseline_latencies(test['question_text'])
    no_tools = attach_llm(test, NO_TOOLS, lo, hi)
    agent = attach_llm(test, AGENT, lo, hi)
    in_llm_band = in_band(test['baseline_prob'], lo, hi)

    decisions = {
        'baseline': decide(agent, threshold, lo, hi, use_llm=False),
        'cascade_no_tools': decide(no_tools, threshold, lo, hi),
        'cascade_agent': decide(agent, threshold, lo, hi),
        'cascade_agent_humans': decide(agent, threshold, lo, hi, use_humans=True),
    }
    rows = [
        system_row('Baseline (TF-IDF + logistic regression)', agent, decisions['baseline'], base_latency, None),
        system_row('Cascade: baseline + LLM without tools', no_tools, decisions['cascade_no_tools'],
                   base_latency + no_tools['llm_latency_s'].to_numpy(), in_llm_band),
        system_row('Cascade: baseline + agent with tools', agent, decisions['cascade_agent'],
                   base_latency + agent['llm_latency_s'].to_numpy(), in_llm_band),
        system_row('Cascade: baseline + agent + human review', agent, decisions['cascade_agent_humans'],
                   base_latency + agent['llm_latency_s'].to_numpy(), in_llm_band),
    ]

    target = test['target'].to_numpy()
    preds = {k: resolved_labels(v, target) for k, v in decisions.items()}
    band_only = {}
    for name, labels in [('baseline', (test['baseline_prob'] >= threshold).astype(int).to_numpy()),
                         ('no_tools', (no_tools['llm_label'] == 'flag').astype(int).to_numpy()),
                         ('agent', (agent['llm_label'] == 'flag').astype(int).to_numpy())]:
        p, r, f = precision_recall_f1(target[in_llm_band], labels[in_llm_band])
        band_only[name] = {'precision': round(p, 3), 'recall': round(r, 3), 'f1': round(f, 3), 'pred': labels}
    comparisons = {}
    for name, (a, b, mask) in {
        'cascade_agent minus baseline (all test)': (preds['cascade_agent'], preds['baseline'], slice(None)),
        'cascade_agent minus cascade_no_tools (all test)': (preds['cascade_agent'], preds['cascade_no_tools'], slice(None)),
        'agent minus no_tools (band only)': (band_only['agent']['pred'], band_only['no_tools']['pred'], in_llm_band),
        'agent minus baseline (band only)': (band_only['agent']['pred'], band_only['baseline']['pred'], in_llm_band),
    }.items():
        diff, low, high, p = paired_bootstrap_f1_diff(target[mask], a[mask], b[mask])
        comparisons[name] = {'f1_diff': round(diff, 3), 'ci_95': [round(low, 3), round(high, 3)], 'share_not_better': round(p, 3)}

    results = {
        'test_questions': len(test),
        'test_positives': int(target.sum()),
        'band_questions': int(in_llm_band.sum()),
        'band_positives': int(target[in_llm_band].sum()),
        'systems': rows,
        'band_only': {k: {m: v[m] for m in ['precision', 'recall', 'f1']} for k, v in band_only.items()},
        'paired_bootstrap': comparisons,
    }
    with open('results/results.json', 'w') as f:
        json.dump(results, f, indent=2)

    lines = ['| System | Precision | Recall | F1 (95% CI) | Cost / 1k questions | p50 latency | p95 latency | % to LLM | % to humans | LLM reliability |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        reliability = '-' if r['llm_reliability'] is None else f"{100 * r['llm_reliability']:.1f}%"
        lines.append(f"| {r['system']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} ({r['f1_ci_95'][0]:.3f}-{r['f1_ci_95'][1]:.3f}) | "
                     f"${r['cost_per_1000_usd']:.4f} | {ms(r['p50_latency_s'])} | {ms(r['p95_latency_s'])} | "
                     f"{100 * r['share_to_llm']:.1f}% | {100 * r['share_to_humans']:.1f}% | {reliability} |")
    with open('results/results_table.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')

    out = test[['qid', 'target', 'baseline_prob']].copy()
    for name, d in decisions.items():
        out[name] = d
    out['agent_confidence'] = agent['llm_confidence']
    out['no_tools_label'] = no_tools['llm_label']
    out.to_csv('results/test_predictions.csv', index=False)
    print('\n'.join(lines))
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
