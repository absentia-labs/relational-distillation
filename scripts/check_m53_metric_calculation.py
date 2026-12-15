#!/usr/bin/env python3
"""Independent endpoint-loop and explicit-resampling checks for M53 scoring."""
import csv
import io
import json
from pathlib import Path

import numpy as np

import sys
import pathlib
# `python -I` does not put this script's directory on sys.path, so the
# sibling import below needs it named explicitly.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from recompute_m53_sensitivity import bootstrap, organizer_transform, verify

base = Path(__file__).resolve().parents[1]
provenance = json.loads((base/'data/M53_prediction_provenance.json').read_text())
z = verify(base/'data/M53_prediction_evidence.npz', provenance)
result = json.loads((base/'data/m53_sensitivity/M53_metric_sensitivity.json').read_text())
original = json.loads((base/'data/M53_results.json').read_text())
checks = {'prediction_vectors_verified': 180, 'endpoint_seed_score_checks': 0,
          'original_raw_comparison_checks': 0, 'explicit_bootstrap_comparison_checks': 0}
rows = list(csv.DictReader(io.StringIO(z['source_test_csv_utf8'].tobytes().decode('utf-8-sig'))))
for pop, mask in [('primary', np.ones(2282, dtype=bool)), ('strict_scaffold_diagnostic', z['strict_mask'])]:
    selected_rows = z['row_positions_in_public_test_csv'][mask]
    sensitivity = result['post_hoc_organizer_scale_RAE'][pop]
    per_arm_scores = []
    for ai, arm in enumerate(z['arms']):
        per_seed = []
        for si, seed in enumerate(z['split_seeds']):
            per_endpoint = []
            for e, endpoint in enumerate(z['endpoints']):
                pred = z['predictions'][ai, si, mask, e]
                truth = np.array([float(rows[i][endpoint]) if rows[i][endpoint].strip().lower() not in ('', 'na', 'nan', 'null') else np.nan for i in selected_rows])
                present = np.isfinite(truth)
                pred, truth = pred[present], truth[present]
                if endpoint.lower() != 'logd':
                    pred = np.log10(np.clip(pred, a_min=0, a_max=None)+1)
                    truth = np.log10(np.clip(truth, a_min=0, a_max=None)+1)
                score = np.mean(np.abs(truth-pred))/np.mean(np.abs(truth-np.mean(truth)))
                per_endpoint.append(score)
                checks['endpoint_seed_score_checks'] += 1
            per_seed.append(per_endpoint)
        per_arm_scores.append(per_seed)
        np.testing.assert_allclose(np.mean(per_seed), sensitivity['macro_scores'][arm], rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(np.mean(per_seed, axis=1), sensitivity['seed_macro_scores'][arm], rtol=1e-13, atol=1e-14)
    for baseline in ['F3', 'D', 'B']:
        a = result['original_raw_nMAE'][pop]['comparisons']['C_vs_'+baseline]
        b = original[pop]['comparisons_C_vs'][baseline]
        np.testing.assert_allclose(a['absolute_gain_positive_favors_first_arm'], b['absolute_gain_positive_favors_C'], atol=1e-14, rtol=1e-13)
        np.testing.assert_allclose(a['paired_scaffold_bootstrap']['95pct_percentile'], b['paired_scaffold_bootstrap']['95pct_percentile'], atol=1e-14, rtol=1e-13)
        checks['original_raw_comparison_checks'] += 1
    # Verify the multiplicity-weighted bootstrap against explicit duplicated rows.
    y = organizer_transform(z['targets'][mask], z['endpoints'])
    pred = organizer_transform(z['predictions'][:, :, mask, :], z['endpoints'])
    observed = np.isfinite(y)
    losses = np.where(observed[None, None, :, :], np.abs(pred-y), 0).mean(axis=1)
    _, groups = np.unique(z['scaffold_strings'][mask], return_inverse=True)
    k = groups.max()+1
    pairs = {'C_vs_F3': (0, 1), 'C_vs_D': (2, 1), 'C_vs_B': (3, 1), 'D_vs_F3': (0, 2)}
    fast = bootstrap(losses, y, observed, groups, None, 'organizer_scale_RAE', pairs, 64, 53001)
    direct = {key: [] for key in pairs}
    rng = np.random.default_rng(53001)
    row_indexes = [np.flatnonzero(groups == i) for i in range(k)]
    for _ in range(64):
        sampled = rng.integers(0, k, k)
        ix = np.concatenate([row_indexes[g] for g in sampled])
        scores = []
        for ai in range(4):
            ep = []
            for e in range(9):
                obs = observed[ix, e]
                truth = y[ix, e][obs]
                pred_e = pred[ai][:, ix, e][:, obs]
                ep.append(np.abs(pred_e-truth).mean()/np.abs(truth-truth.mean()).mean())
            scores.append(np.mean(ep))
        for key, (bi, ci) in pairs.items():
            direct[key].append(scores[bi]-scores[ci])
    for key in pairs:
        np.testing.assert_allclose(np.quantile(direct[key], [.025, .975]), fast[key]['95pct_percentile'], rtol=1e-11, atol=1e-13)
        checks['explicit_bootstrap_comparison_checks'] += 1
checks['status'] = 'PASS'
checks['interpretation'] = 'Recomputation of locked predictions, not training or GPU inference replay.'
(base/'data/m53_sensitivity/M53_sensitivity_verification.json').write_text(json.dumps(checks, indent=2)+'\n')
print(json.dumps(checks, indent=2))
