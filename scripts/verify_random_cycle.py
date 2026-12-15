#!/usr/bin/env python3
"""Exhaustive checks of the random single-cycle control, including zero rows.

    python3 -I scripts/verify_random_cycle.py [--output <dir>]
"""
import argparse
import itertools
import json
from pathlib import Path

# Writes to work/ by default. The archived record under data/ is
# pinned by MANIFEST_SHA256.json, and re-derived floating-point error
# magnitudes differ in their last bits between library versions, so
# overwriting it would break the delivered digests for no reason.
# scripts/replay_records.py runs this and compares the two.
ROOT = Path(__file__).resolve().parents[1]

import numpy as np


def off(x):
    y = x.copy()
    np.fill_diagonal(y, 0)
    return y


def cycles(n):
    for tail in itertools.permutations(range(1, n)):
        order = np.array((0,)+tail)
        p = np.empty(n, dtype=int)
        p[order] = np.roll(order, -1)
        yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'work',
                    help='directory for the record (default: work/)')
    opts = ap.parse_args()          # not `a`: the loops below use that name
    opts.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202652)
    out = {'status': 'PASS', 'scope': 'Exact finite enumeration and numerical derivative checks; no model fitting.',
           'banks': [], 'total_single_cycles': 0}
    for n in range(3, 9):
        u = rng.normal(size=(n, 4))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u[0] = 0
        u[1] *= .5
        a = rng.normal(size=(n, 3))
        g, ka = u@u.T, off(a@a.T)
        m = n*(n-1)
        row = off(g).sum(axis=1)
        mu = row.sum()/m
        expected = off((row.sum()-row[:, None]-row[None, :])/((n-1)*(n-2)))
        mean_g, mean_grad = np.zeros_like(g), np.zeros_like(a)
        loss, count = 0., 0
        for p in cycles(n):
            target = off(g[np.ix_(p, p)])
            mean_g += target
            loss += np.sum((ka-target)**2)/m
            mean_grad += 4*(ka-target)@a/m
            count += 1
        mean_g /= count
        mean_grad /= count
        loss /= count
        constant = (np.sum(off(g)**2)-np.sum(expected**2))/m
        loss_expected = np.sum((ka-expected)**2)/m+constant
        gradient_expected = 4*(ka-expected)@a/m
        np.testing.assert_allclose(mean_g, expected, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(loss, loss_expected, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(mean_grad, gradient_expected, atol=2e-12, rtol=2e-12)
        assert constant >= -1e-14
        assert np.max(np.abs(off(expected-mu))) <= 4/(n-2)+1e-12
        # Verify the finite-bank refinement against the independently
        # enumerated cycle mean, including nonunit and zero teacher rows.
        row_means = row/(n-1)
        centered = row_means-mu
        row_sd = np.sqrt(np.mean(centered**2))
        delta = mean_g-off(np.full_like(g, mu))
        correction_squared = 2*np.sum(centered**2)/(n-2)
        rms_expected = np.sqrt(2)*row_sd/np.sqrt((n-1)*(n-2))
        correction_matrix = (2*np.diag(centered)-centered[:,None]
                             -centered[None,:])/(n-2)
        np.testing.assert_allclose(delta, correction_matrix, atol=3e-13, rtol=3e-13)
        np.testing.assert_allclose(np.sum(delta**2), correction_squared,
                                   atol=3e-13, rtol=3e-13)
        np.testing.assert_allclose(np.linalg.norm(delta)/np.sqrt(m), rms_expected,
                                   atol=3e-13, rtol=3e-13)
        unrestricted_gradient = 4*(ka-off(np.full_like(g,mu)))@a/m
        gradient_difference = mean_grad-unrestricted_gradient
        gradient_bound = 4*np.linalg.norm(a,2)*np.sqrt(2*n/(n-2))*row_sd/m
        np.testing.assert_allclose(gradient_difference,-4*delta@a/m,
                                   atol=3e-12, rtol=3e-12)
        assert np.linalg.norm(gradient_difference) <= gradient_bound+3e-12
        numeric = np.zeros_like(a)
        h = 1e-5
        def objective(v):
            return np.sum((off(v@v.T)-expected)**2)/m+constant
        for i, j in np.ndindex(a.shape):
            ap, am = a.copy(), a.copy()
            ap[i, j] += h
            am[i, j] -= h
            numeric[i, j] = (objective(ap)-objective(am))/(2*h)
        np.testing.assert_allclose(numeric, gradient_expected, atol=1e-8, rtol=1e-8)
        frame_error = None
        unrestricted_count = 0
        if n <= 7:
            au = a/np.linalg.norm(a, axis=1, keepdims=True)
            ku = off(au@au.T)
            perm_loss = 0.
            for p in itertools.permutations(range(n)):
                target = off(g[np.ix_(p, p)])
                perm_loss += np.sum((ku-target)**2)/m
                unrestricted_count += 1
            perm_loss /= unrestricted_count
            frame = (np.sum((au.T@au)**2)-2*mu*np.sum(au.sum(axis=0)**2)
                     +(2*mu-1)*n+np.sum(off(g)**2))/m
            frame_error = abs(perm_loss-frame)
            np.testing.assert_allclose(perm_loss, frame, atol=2e-13, rtol=2e-13)
        out['banks'].append({'n': n, 'cycles': count, 'unrestricted_permutations': unrestricted_count,
                             'target_max_error': float(np.max(np.abs(mean_g-expected))),
                             'loss_error': float(abs(loss-loss_expected)),
                             'gradient_max_error': float(np.max(np.abs(mean_grad-gradient_expected))),
                             'finite_difference_max_error': float(np.max(np.abs(numeric-gradient_expected))),
                             'target_variance_constant': float(constant), 'frame_potential_error': frame_error,
                             'teacher_row_mean_sd': float(row_sd),
                             'correction_norm_squared_error': float(abs(np.sum(delta**2)-correction_squared)),
                             'correction_normalized_rms': float(rms_expected),
                             'gradient_mean_difference_norm': float(np.linalg.norm(gradient_difference)),
                             'gradient_mean_difference_bound': float(gradient_bound)})
        out['total_single_cycles'] += count
    assert out['total_single_cycles'] == 5912
    out['constant_row_mean_cases'] = []
    for n in range(3, 9):
        # A centered regular simplex, identical rows, and a zero bank give
        # different Gram spectra with exactly constant off-diagonal row means.
        for name,u in [('simplex',np.eye(n)-np.ones((n,n))/n),
                       ('identical',np.ones((n,1))),('zero',np.zeros((n,1)))]:
            g = u@u.T
            mu = np.sum(off(g))/(n*(n-1))
            enumerated = np.mean([off(g[np.ix_(q,q)]) for q in cycles(n)],axis=0)
            max_error = float(np.max(np.abs(enumerated-off(np.full_like(g,mu)))))
            assert max_error < 3e-13
            out['constant_row_mean_cases'].append({'n':n,'bank':name,
                                                   'target_mean_max_error':max_error})
    out['conjugacy_classes'] = []
    for sizes in [(2, 2), (2, 3), (3, 3), (2, 2, 2), (2, 2, 3), (7,)]:
        n = sum(sizes)
        p0 = np.empty(n, dtype=int)
        start = 0
        for length in sizes:
            group = np.arange(start, start+length)
            p0[group] = np.roll(group, -1)
            start += length
        u = rng.normal(size=(n, 4))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u[0] = 0
        g = u@u.T
        row = off(g).sum(axis=1)
        gamma = 2*sizes.count(2)/n
        single = off((row.sum()-row[:, None]-row[None, :])/((n-1)*(n-2)))
        correction = gamma*(row.sum()-(n-1)*(row[:, None]+row[None, :])
                            +(n-1)*(n-2)*g)/((n-1)*(n-2)*(n-3))
        expected = off(single+correction)
        mean, count = np.zeros_like(g), 0
        for sigma in itertools.permutations(range(n)):
            sigma = np.array(sigma)
            p = sigma[p0[np.argsort(sigma)]]
            mean += off(g[np.ix_(p, p)])
            count += 1
        mean /= count
        np.testing.assert_allclose(mean, expected, atol=2e-12, rtol=2e-12)
        out['conjugacy_classes'].append({'cycle_lengths': sizes, 'states': n,
                                         'relabelings': count, 'reciprocal_state_fraction': gamma,
                                         'target_max_error': float(np.max(np.abs(mean-expected)))})
    target = opts.output/'RANDOM_CYCLE_VERIFICATION.json'
    target.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
