"""How test F1 moves if the operating point moves. Reporting only: the operating point
was fixed on val and dev before this ran, and nothing here feeds back into it.

Writes results/sensitivity.csv and results/sensitivity.png.
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from cascade import HUMAN_CONFIDENCE_CUTOFF, LLM_SHARE, band_limits, decide, resolved_labels  # noqa: E402
from evaluate import AGENT, NO_TOOLS, attach_llm, load_config, load_split  # noqa: E402
from metrics import precision_recall_f1  # noqa: E402

# Colorblind-checked pair (blue/orange), plus different markers and direct labels.
BLUE = '#257de0'
ORANGE = '#f47230'


def f1_of(decision, target):
    return precision_recall_f1(target, resolved_labels(decision, target))[2]


def main():
    threshold, lo, hi = load_config()
    val = pd.read_csv('data/models/scores_val.csv')
    test = load_split('test')
    target = test['target'].to_numpy()
    variants = {'no tools': attach_llm(test, NO_TOOLS, lo, hi), 'agent': attach_llm(test, AGENT, lo, hi)}

    rows = []
    # A narrower band sits inside the 10% one, so every question it sends is already cached.
    for share in [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]:
        for name, df in variants.items():
            if share == 0:
                decision = decide(df, threshold, lo, hi, use_llm=False)
            else:
                s_lo, s_hi = band_limits(val['baseline_prob'], threshold, share)
                decision = decide(df, threshold, s_lo, s_hi)
            rows.append({'sweep': 'llm_share', 'variant': name, 'x': share, 'f1': round(f1_of(decision, target), 4)})
    for cutoff in [0.0, 0.8, 0.85, 0.9, 0.95, 1.0]:
        decision = decide(variants['agent'], threshold, lo, hi, use_humans=True, cutoff=cutoff)
        rows.append({'sweep': 'human_cutoff', 'variant': 'agent', 'x': cutoff,
                     'share_to_humans': round(float((decision == 'human_review').mean()), 4),
                     'f1': round(f1_of(decision, target), 4)})
    table = pd.DataFrame(rows)
    table.to_csv('results/sensitivity.csv', index=False)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for name, color, marker in [('no tools', ORANGE, 's'), ('agent', BLUE, 'o')]:
        part = table[(table['sweep'] == 'llm_share') & (table['variant'] == name)]
        left.plot(100 * part['x'], part['f1'], color=color, marker=marker, markersize=8, linewidth=2, label=f'cascade, LLM {name}')
        left.annotate(name, (100 * part['x'].iloc[-1], part['f1'].iloc[-1]), xytext=(6, 0), textcoords='offset points', va='center')
    left.axvline(100 * LLM_SHARE, color='#9c9c9c', linewidth=1, linestyle='--')
    left.set_xlabel('LLM band size (% of val traffic, set on val)')
    left.set_xlim(-0.5, 12)
    left.set_ylabel('F1, insincere class (test)')
    left.set_title('Wider LLM band')
    left.legend(frameon=False, loc='lower left')

    part = table[table['sweep'] == 'human_cutoff']
    right.plot(100 * part['share_to_humans'], part['f1'], color=BLUE, marker='o', markersize=8, linewidth=2)
    # Neighboring cutoffs sit close together, so labels alternate below and above the line.
    for i, (_, r) in enumerate(part.iterrows()):
        offset = (6, -12) if i % 2 == 0 else (-4, 8)
        right.annotate(f"≤{r['x']:.2f}" if r['x'] else 'none', (100 * r['share_to_humans'], r['f1']), xytext=offset,
                       textcoords='offset points', fontsize=8, ha='left' if i % 2 == 0 else 'right')
    chosen = part[part['x'] == HUMAN_CONFIDENCE_CUTOFF].iloc[0]
    right.scatter([100 * chosen['share_to_humans']], [chosen['f1']], s=160, facecolors='none', edgecolors='black', linewidths=1.5, zorder=3)
    right.set_xlabel('% of test questions sent to humans')
    right.set_xlim(-0.3, 4.6)
    right.margins(y=0.15)
    right.set_title('Agent + humans, by confidence cutoff\n(circled: the cutoff chosen on dev)')
    for ax in (left, right):
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig('results/sensitivity.png', dpi=110)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
