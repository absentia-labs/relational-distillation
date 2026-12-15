#!/usr/bin/env python3
"""Verify locked evidence and recompute raw M53 and POST-HOC organizer-scale RAE.

Requires only Python >=3.9 and NumPy. No network, fitting, GPU, or private paths.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def parse_csv(raw, endpoints):
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    keys = [[r['Molecule Name'].strip(), r['SMILES'].strip()] for r in rows]
    values = np.array([[float(r[e]) if r[e].strip().lower() not in ('', 'nan', 'na', 'null')
                       else np.nan for e in endpoints] for r in rows], dtype=np.float64)
    assert len(keys) == len(set(k[0] for k in keys)) and not np.isinf(values).any()
    return keys, values


def verify(evidence, provenance):
    assert digest(evidence.read_bytes()) == provenance['npz_sha256'], 'NPZ digest mismatch'
    lock_raw = provenance['test_lock_json_utf8'].encode()
    assert digest(lock_raw) == provenance['test_lock_sha256']
    lock = json.loads(lock_raw)
    assert lock['status'] == 'ALL_180_PREDICTIONS_LOCKED'
    prep_raw = provenance['prepared_complete_json_utf8'].encode()
    assert digest(prep_raw) == lock['prepared']
    prep = json.loads(prep_raw)
    z = dict(np.load(evidence, allow_pickle=False))
    source_inputs = z['source_inputs_json_utf8'].tobytes()
    assert digest(source_inputs) == prep['files']['inputs.json']
    inp = json.loads(source_inputs)
    endpoints = z['endpoints'].tolist()
    assert endpoints == [c['name'] for c in inp['contexts']]
    for name in ['train', 'test']:
        raw = z[f'source_{name}_csv_utf8'].tobytes()
        assert digest(raw) == lock['data'][f'expansion_data_{name}.csv'] == prep['identity']['dataset'][f'expansion_data_{name}.csv']
        keys, values = parse_csv(raw, endpoints)
        assert keys == inp[name+'_keys'], 'Ordered identity mismatch'
        if name == 'test':
            pos = np.array(inp['primary_rows'])
            np.testing.assert_array_equal(pos, z['row_positions_in_public_test_csv'])
            np.testing.assert_equal(values[pos], z['targets'])
            np.testing.assert_array_equal(np.array(keys)[:, 0][pos], z['molecule_names'])
            np.testing.assert_array_equal(np.array(keys)[:, 1][pos], z['smiles'])
        else:
            for e, c in enumerate(inp['contexts']):
                y = values[c['training_rows'], e]
                assert np.isfinite(y).all()
                np.testing.assert_allclose(np.mean(np.abs(y-np.median(y))), z['raw_training_context_scales'][e], rtol=1e-14, atol=0)
    np.testing.assert_array_equal(z['observed'], np.isfinite(z['targets']))
    np.testing.assert_array_equal(z['strict_mask'], np.isin(pos, inp['strict_rows']))
    np.testing.assert_array_equal(z['scaffold_strings'], np.array(inp['test_scaffolds'])[pos])
    _, cluster_ids = np.unique(z['scaffold_strings'], return_inverse=True)
    np.testing.assert_array_equal(cluster_ids, z['scaffold_cluster_ids'])
    assert z['predictions'].shape == (4, 5, 2282, 9) and np.isfinite(z['predictions']).all()
    n = 0
    for ai, arm in enumerate(z['arms']):
        for si, seed in enumerate(z['split_seeds']):
            for e in range(len(endpoints)):
                key = f's{seed}_{arm}/{e}'
                proof = provenance['prediction_proofs'][key]
                raw = proof['complete_json_utf8'].encode()
                assert digest(raw) == lock['predictions'][key], 'Locked manifest mismatch'
                complete = json.loads(raw)
                assert complete['identity']['prepared'] == lock['prepared']
                buf = io.BytesIO()
                np.save(buf, z['predictions'][ai, si, :, e], allow_pickle=False)
                assert digest(buf.getvalue()) == complete['files']['prediction.npy'] == proof['prediction_npy_sha256'], 'Prediction digest mismatch'
                n += 1
    assert n == len(lock['predictions']) == 180
    return z


def organizer_transform(values, endpoints):
    out = values.copy()
    for e, name in enumerate(endpoints):
        if name != 'LogD':
            out[..., e] = np.log10(1 + np.maximum(out[..., e], 0))
    return out


def bootstrap(errors_mean_seed, y, observed, groups, scales, metric, comparisons, draws, seed):
    """Common scaffold draws across endpoints and arms, fitted models fixed.

    Test-derived RAE scales are recomputed in every resample. Original raw
    nMAE scales are fixed training-context scales, as in the original protocol.
    """
    k = int(groups.max()) + 1
    n_endpoints = y.shape[1]
    grouped_n = np.zeros((k, n_endpoints))
    np.add.at(grouped_n, groups, observed)
    grouped_error = np.zeros((k, errors_mean_seed.shape[0], n_endpoints))
    np.add.at(grouped_error, groups, errors_mean_seed.transpose(1, 0, 2))
    safe_y = np.where(observed, y, 0)
    grouped_y = np.zeros((k, n_endpoints))
    np.add.at(grouped_y, groups, safe_y)
    rng = np.random.default_rng(seed)
    gains = {key: [] for key in comparisons}
    macro_by_arm = []
    for _ in range(draws):
        sampled = rng.integers(0, k, k)
        multiplicity = np.bincount(sampled, minlength=k)
        counts = multiplicity @ grouped_n
        if np.any(counts <= 0):
            continue
        if metric == 'organizer_scale_RAE':
            mean = (multiplicity @ grouped_y) / counts
            weights = multiplicity[groups, None]
            scale = (weights * np.where(observed, np.abs(y-mean), 0)).sum(axis=0)/counts
        else:
            scale = scales
        if not (np.isfinite(scale).all() and np.all(scale > 0)):
            continue
        error_sum = (grouped_error * multiplicity[:, None, None]).sum(axis=0)
        macro = (error_sum/counts/scale).mean(axis=1)
        macro_by_arm.append(macro)
        for key, (baseline, candidate) in comparisons.items():
            gains[key].append(float(macro[baseline]-macro[candidate]))
    assert len(macro_by_arm) >= .95*draws
    return {
        key: {'95pct_percentile': np.quantile(v, [.025, .975]).tolist(),
              'successful_resamples': len(v), 'scaffold_clusters': k,
              'draws_requested': draws, 'seed': seed,
              'rae_denominator_recomputed_per_resample': metric == 'organizer_scale_RAE',
              'interpretation': 'Conditional on the five fitted repetitions per arm and observed endpoint support; no seed or model refitting.'}
        for key, v in gains.items()}


def summarize(z, mask, metric, draws, seed):
    y = z['targets'][mask]
    predictions = z['predictions'][:, :, mask, :]
    endpoints, arms = z['endpoints'].tolist(), z['arms'].tolist()
    observed = np.isfinite(y)
    counts = observed.sum(axis=0)
    assert np.all(counts >= 20)
    if metric == 'organizer_scale_RAE':
        y = organizer_transform(y, endpoints)
        predictions = organizer_transform(predictions, endpoints)
        test_mean = np.nanmean(y, axis=0)
        scales = np.nansum(np.abs(y-test_mean), axis=0)/counts
    else:
        scales = z['raw_training_context_scales']
    assert np.isfinite(scales).all() and np.all(scales > 0)
    errors = np.where(observed[None, None, :, :], np.abs(predictions-y), 0.)
    maes = errors.sum(axis=2)/counts
    score = maes/scales
    macro = score.mean(axis=(1, 2))
    _, groups = np.unique(z['scaffold_strings'][mask], return_inverse=True)
    comparisons = {f'{candidate}_vs_{baseline}': (arms.index(baseline), arms.index(candidate))
                   for candidate, baseline in [('C', 'F3'), ('C', 'D'), ('C', 'B'), ('D', 'F3')]}
    intervals = bootstrap(errors.mean(axis=1), y, observed, groups, scales, metric, comparisons, draws, seed)
    comparisons_out = {}
    for key, (bi, ci) in comparisons.items():
        endpoint_gains = (score[bi]-score[ci]).mean(axis=0)
        seed_gains = (score[bi]-score[ci]).mean(axis=1)
        comparisons_out[key] = {
            'absolute_gain_positive_favors_first_arm': float(macro[bi]-macro[ci]),
            'relative_reduction_percent': float(100*(1-macro[ci]/macro[bi])),
            'endpoint_wins': int((endpoint_gains > 1e-12).sum()),
            'endpoint_losses': int((endpoint_gains < -1e-12).sum()),
            'endpoint_ties': int((np.abs(endpoint_gains) <= 1e-12).sum()),
            'seed_gains': seed_gains.tolist(), 'seed_wins': int((seed_gains > 1e-12).sum()),
            'endpoint_gains': dict(zip(endpoints, endpoint_gains.tolist())),
            'paired_scaffold_bootstrap': intervals[key]}
    rows = []
    for e, name in enumerate(endpoints):
        rows.append({'endpoint': name, 'observed_test_rows': int(counts[e]),
                     'normalization_scale': float(scales[e]),
                     **{arm+'_MAE': float(maes[ai, :, e].mean()) for ai, arm in enumerate(arms)},
                     **{arm+'_score_mean': float(score[ai, :, e].mean()) for ai, arm in enumerate(arms)},
                     **{arm+'_score_sd_across_seeds': float(score[ai, :, e].std(ddof=1)) for ai, arm in enumerate(arms)},
                     'C_vs_F3_percent_reduction': float(100*(1-maes[arms.index('C'), :, e].mean()/maes[arms.index('F3'), :, e].mean()))})
    return {'test_rows': int(mask.sum()), 'metric': metric,
            'macro_scores': dict(zip(arms, macro.tolist())),
            'seed_macro_scores': {arm: score[ai].mean(axis=1).tolist() for ai, arm in enumerate(arms)},
            'comparisons': comparisons_out, 'endpoints': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parents[1]
    p.add_argument('--evidence', type=Path, default=base/'data/M53_prediction_evidence.npz')
    p.add_argument('--provenance', type=Path, default=base/'data/M53_prediction_provenance.json')
    p.add_argument('--output', type=Path, default=base/'work/m53_sensitivity')
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    provenance = json.loads(a.provenance.read_text())
    z = verify(a.evidence, provenance)
    a.output.mkdir(parents=True, exist_ok=True)
    out = {'status': 'VERIFIED_LOCKED_PREDICTIONS', 'prediction_vectors_verified': 180,
           'post_hoc_notice': 'Organizer-scale RAE was computed during manuscript revision after original results were viewed. Models, hyperparameters and predictions were not changed.',
           'aggregation': 'Equally weighted mean over nine endpoint scores and five fitted repetitions; not a prediction ensemble or an official leaderboard result.',
           'sensitivity_definition': 'LogD unchanged; otherwise transform both targets and predictions as log10(1+max(value,0)). Endpoint RAE denominator is mean absolute deviation of transformed observed test values about their test mean, calculated separately for each analysis population.',
           'original_metric_definition': 'Raw-release-scale MAE divided by training-context mean absolute deviation about its median.',
           'bootstrap_definition': 'Paired joint scaffold cluster resampling over rows, fitted models fixed, 2000 draws by default and seed 53001; transformed test-based RAE denominator recomputed within each bootstrap draw.',
           'split_seeds': z['split_seeds'].tolist(), 'evidence_sha256': provenance['npz_sha256'],
           'original_raw_nMAE': {}, 'post_hoc_organizer_scale_RAE': {}}
    for metric, section in [('raw_nMAE', 'original_raw_nMAE'), ('organizer_scale_RAE', 'post_hoc_organizer_scale_RAE')]:
        for population, mask in [('primary', np.ones(len(z['targets']), dtype=bool)), ('strict_scaffold_diagnostic', z['strict_mask'])]:
            result = summarize(z, mask, metric, a.draws, 53001)
            out[section][population] = result
            filename = a.output/f'{metric}_{population}_endpoints.csv'
            with filename.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(result['endpoints'][0]))
                w.writeheader(); w.writerows(result['endpoints'])
            print(metric, population, json.dumps(result['macro_scores']), flush=True)
            for comp, values in result['comparisons'].items():
                print(comp, 'gain', values['absolute_gain_positive_favors_first_arm'], 'pct', values['relative_reduction_percent'], 'wins', values['endpoint_wins'], 'seedwins', values['seed_wins'], 'CI', values['paired_scaffold_bootstrap']['95pct_percentile'], flush=True)
    (a.output/'M53_metric_sensitivity.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
