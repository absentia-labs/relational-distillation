#!/usr/bin/env python3
"""Build the endpoint-omission table from the verified crossed reanalysis.

This script once also drew figures/guidance_evidence.pdf, and kept doing
so after build_m54_figure.py took that figure over. Two generators wrote
one delivered path and the older one won whenever it ran last: its figure
is a different shape (6.75x2.55 in against the delivered 6.74x1.46), and
it stamped a creation date the delivered file does not carry, so running
it replaced a reproducible figure with one that is neither current nor
byte-stable. That half is removed; build_m54_figure.py owns the figure.
"""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
X = json.loads((ROOT/'data/m53_crossed/M53_crossed_uncertainty.json').read_text())
OLD = json.loads((ROOT/'data/m53_sensitivity/M53_metric_sensitivity.json').read_text())


def interval(v):
    return '['+', '.join(f'{x:.5f}' for x in v)+']'


def build_tables():
    lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{Post-hoc interval sensitivity. Positive gain in A vs B means lower error for A. All intervals in this table use 10,000 draws. The original 2,000-draw conditional intervals remain reported separately. Crossed intervals resample paired repetitions and scaffolds independently.}',
             r'\label{tab:crossed-full}', r'\begin{tabular}{llrrrr}', r'\toprule',
             r'Population / scale & Contrast & Gain & Scaffold only & Repetition only & Crossed\\', r'\midrule']
    omissions = [r'\begin{table}[htbp]', r'\centering', r'\small',
                 r'\caption{Exhaustive endpoint-omission sensitivity. Counts report positive mean gains after omission. Ranges are the minimum and maximum remaining mean gain after removing two endpoints. No subset replaces the original panel.}',
                 r'\label{tab:omission}', r'\begin{tabular}{llrrr}', r'\toprule',
                 r'Population / scale & Contrast & Omit one: positive & Omit two: positive & Two-omission range\\', r'\midrule']
    for metric, label in [('raw_nMAE', 'Raw nMAE'), ('organizer_scale_RAE', 'Organizer RAE')]:
        for cohort, cohort_label in [('primary', 'Primary'), ('strict_scaffold_diagnostic', 'Strict')]:
            block = X['analyses'][metric+'__'+cohort]
            for j, key in enumerate(['C_vs_F3', 'D_vs_F3', 'C_vs_D', 'C_vs_B']):
                rec = block['comparisons'][key]
                heading = cohort_label+' / '+label if j == 0 else ''
                name = key.replace('_vs_', ' vs ')
                fields = [heading, name, f"{rec['gain']:.5f}"]
                fields += [interval(rec['intervals'][x]) for x in ['scaffold_only', 'seed_only', 'crossed_seed_scaffold']]
                lines.append(' & '.join(fields)+r'\\')
                if key != 'C_vs_B':
                    a, b = [rec['endpoint_deletion_sensitivity'][f'omit_{k}'] for k in (1, 2)]
                    omissions.append(' & '.join([heading, name, f"{a['positive']}/{a['total']}", f"{b['positive']}/{b['total']}", interval([b['minimum']['gain'], b['maximum']['gain']])])+r'\\')
            lines.append(r'\midrule')
            omissions.append(r'\midrule')
    for seq, filename in [(lines, 'm53_crossed_intervals.tex'), (omissions, 'm53_endpoint_omissions.tex')]:
        seq[-1] = r'\bottomrule'
        seq.extend([r'\end{tabular}', r'\end{table}'])
        (ROOT/'tables'/filename).write_text('\n'.join(seq)+'\n')


if __name__ == '__main__':
    build_tables()
