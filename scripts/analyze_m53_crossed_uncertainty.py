#!/usr/bin/env python3
"""Post-hoc paired seed x scaffold sensitivity on the 180 locked predictions.

No fitting or hyperparameter selection. Original primary estimates and original
conditional intervals are retained. Five fitted repetitions do not justify a
claim of calibrated coverage for new training runs or new chemical campaigns.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import sys
import pathlib
# `python -I` does not put this script's directory on sys.path, so the
# sibling import below needs it named explicitly.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from recompute_m53_sensitivity import organizer_transform, verify

ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = [('C', 'F3'), ('D', 'F3'), ('C', 'D'), ('C', 'B')]


def deletion_ranges(gains, names):
    out = {}
    for k in (1, 2):
        records = []
        for dropped in itertools.combinations(range(len(names)), k):
            keep = np.ones(len(names), dtype=bool)
            keep[list(dropped)] = False
            records.append({'omitted': [names[i] for i in dropped],
                            'gain': float(np.mean(gains[keep]))})
        out[f'omit_{k}'] = {'positive': sum(v['gain'] > 0 for v in records),
                            'total': len(records),
                            'minimum': min(records, key=lambda x: x['gain']),
                            'maximum': max(records, key=lambda x: x['gain']),
                            'all': records}
    return out


def calculate(z, mask, metric, draws, seed):
    y = z['targets'][mask].copy()
    pred = z['predictions'][:, :, mask, :].copy()
    names, arms = z['endpoints'].tolist(), z['arms'].tolist()
    observed = np.isfinite(y)
    if metric == 'organizer_scale_RAE':
        y = organizer_transform(y, names)
        pred = organizer_transform(pred, names)
        scales = np.nanmean(np.abs(y-np.nanmean(y, axis=0)), axis=0)
    else:
        scales = z['raw_training_context_scales']
    errors = np.where(observed[None, None], np.abs(pred-y), 0.)
    counts = observed.sum(axis=0)
    scores = errors.sum(axis=2)/counts/scales
    macro = scores.mean(axis=(1, 2))
    _, groups = np.unique(z['scaffold_strings'][mask], return_inverse=True)
    k, r = int(groups.max())+1, pred.shape[1]
    grouped_error = np.zeros((k, len(arms), r, len(names)))
    grouped_n = np.zeros((k, len(names)))
    grouped_y = np.zeros((k, len(names)))
    np.add.at(grouped_error, groups, errors.transpose(2, 0, 1, 3))
    np.add.at(grouped_n, groups, observed)
    np.add.at(grouped_y, groups, np.where(observed, y, 0))
    rng = np.random.default_rng(seed)
    # Paired fitted repetitions are one factor, entire scaffolds the other.
    # Counts are common to all arms and endpoints, preserving their dependence.
    seed_counts = rng.multinomial(r, np.full(r, 1/r), size=draws)
    seed_only = seed_counts @ scores.mean(axis=2).T/r
    conditional, crossed = [], []
    direct_checks = 0
    maximum_check_error = 0.
    for start in range(0, draws, 128):
        stop = min(draws, start+128)
        w = rng.multinomial(k, np.full(k, 1/k), size=stop-start)
        n = w @ grouped_n
        assert np.all(n > 0), 'A resample lacks an observed endpoint'
        if metric == 'organizer_scale_RAE':
            center = (w @ grouped_y)/n
            deviations = np.where(observed[None], np.abs(y[None]-center[:, None]), 0)
            scale = np.einsum('bn,bne->be', w[:, groups], deviations)/n
        else:
            scale = np.broadcast_to(scales, n.shape)
        assert np.isfinite(scale).all() and np.all(scale > 0)
        summed = (w @ grouped_error.reshape(k, -1)).reshape(-1, len(arms), r, len(names))
        per_seed = summed/n[:, None, None, :]/scale[:, None, None, :]
        fixed = per_seed.mean(axis=(2, 3))
        joint = np.einsum('br,bar->ba', seed_counts[start:stop], per_seed.mean(axis=3))/r
        conditional.append(fixed)
        crossed.append(joint)
        # Independent validation: duplicate actual rows and seed predictions,
        # then recompute scores. This does not reuse grouped-error arithmetic.
        if start == 0:
            for b in range(3):
                rows = np.repeat(np.arange(len(y)), w[b, groups])
                rr = np.repeat(np.arange(r), seed_counts[b])
                yy, pp = y[rows], pred[:, rr][:, :, rows]
                direct_scale = (np.nanmean(np.abs(yy-np.nanmean(yy, axis=0)), axis=0)
                                if metric == 'organizer_scale_RAE' else scales)
                direct = (np.nanmean(np.abs(pp-yy), axis=2)/direct_scale).mean(axis=(1, 2))
                maximum_check_error = max(maximum_check_error, float(np.max(np.abs(joint[b]-direct))))
                np.testing.assert_allclose(joint[b], direct, rtol=5e-13, atol=5e-13)
                direct_checks += len(arms)
    distributions = {'scaffold_only': np.concatenate(conditional),
                     'seed_only': seed_only, 'crossed_seed_scaffold': np.concatenate(crossed)}
    out = {'metric': metric, 'rows': len(y), 'scaffolds': k,
           'macro_scores': dict(zip(arms, macro.tolist())),
           'per_seed_endpoint_scores': scores.tolist(), 'arms': arms,
           'endpoints': names, 'comparisons': {},
           'direct_row_and_seed_duplication_checks': direct_checks,
           'maximum_direct_check_error': maximum_check_error}
    arrays = {}
    for candidate, baseline in CONTRASTS:
        key = candidate+'_vs_'+baseline
        ci, bi = arms.index(candidate), arms.index(baseline)
        seed_gain = (scores[bi]-scores[ci]).mean(axis=1)
        endpoint_gain = (scores[bi]-scores[ci]).mean(axis=0)
        record = {'gain': float(macro[bi]-macro[ci]),
                  'relative_reduction_percent': float(100*(1-macro[ci]/macro[bi])),
                  'seed_gains': seed_gain.tolist(),
                  'endpoint_gains': dict(zip(names, endpoint_gain.tolist())),
                  'endpoint_deletion_sensitivity': deletion_ranges(endpoint_gain, names),
                  'intervals': {}}
        for kind, values in distributions.items():
            delta = values[:, bi]-values[:, ci]
            record['intervals'][kind] = np.quantile(delta, [.025, .975]).tolist()
            arrays[key+'__'+kind] = delta
        out['comparisons'][key] = record
    return out, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--draws', type=int, default=10000)
    p.add_argument('--seed', type=int, default=202653)
    p.add_argument('--output', type=Path, default=ROOT/'work/m53_crossed')
    a = p.parse_args()
    assert a.draws >= 100
    provenance = json.loads((ROOT/'data/M53_prediction_provenance.json').read_text())
    z = verify(ROOT/'data/M53_prediction_evidence.npz', provenance)
    prior = json.loads((ROOT/'data/m53_sensitivity/M53_metric_sensitivity.json').read_text())
    result = {'status': 'PASS', 'analysis_status': 'POST_HOC_SENSITIVITY_NO_NEW_MODEL_FITS',
              'draws': a.draws, 'seed': a.seed, 'paired_repetitions': z['split_seeds'].tolist(),
              'evidence_sha256': provenance['npz_sha256'],
              'scope': 'Independent resampling of paired fitted repetitions and scaffold clusters; common weights across all arms and endpoints. Conditional endpoint set and chemical campaign. Only five fitted repetitions; percentile intervals are sensitivity summaries, not a coverage guarantee. Original primary conditional intervals remain unchanged.',
              'deletions': 'Exhaustive descriptive endpoint omission, without choosing a new primary metric or treating endpoints as independent draws.',
              'analyses': {}}
    all_arrays = {}
    for metric, section in [('raw_nMAE', 'original_raw_nMAE'), ('organizer_scale_RAE', 'post_hoc_organizer_scale_RAE')]:
        for cohort, mask in [('primary', np.ones(len(z['targets']), bool)), ('strict_scaffold_diagnostic', z['strict_mask'])]:
            key = metric+'__'+cohort
            out, arrays = calculate(z, mask, metric, a.draws, a.seed)
            for arm, value in out['macro_scores'].items():
                np.testing.assert_allclose(value, prior[section][cohort]['macro_scores'][arm], atol=1e-12, rtol=0)
            result['analyses'][key] = out
            all_arrays.update({key+'__'+k: v for k, v in arrays.items()})
            print(key, flush=True)
            for name, rec in out['comparisons'].items():
                print(name, round(rec['gain'], 8), 'crossed', rec['intervals']['crossed_seed_scaffold'], flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    draws_path = a.output/'M53_crossed_draws.npz'
    np.savez_compressed(draws_path, **all_arrays)
    result['draws_sha256'] = hashlib.sha256(draws_path.read_bytes()).hexdigest()
    (a.output/'M53_crossed_uncertainty.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
