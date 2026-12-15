"""Independent check: the O(n d^2) closed forms equal the direct definitions.

Two statistics are checked, both against a materialized n x n computation:

  raw        L(pi)      = sum_{i!=j} (a_i^T a_j - u_pi(i)^T u_pi(j))^2 / m
  projected  ||J_A^T d||^2 = 4 ||Delta_pi A||_F^2 / m^2 ,
                            Delta_pi = A A^T - T_pi T_pi^T  (hollow already,
                            since row-normalized Grams have unit diagonal)

Part 1 runs every arm on a random subsample, where both n x n Grams are cheap.
Part 2 repeats the projected check on a full bank, for the seed whose D and C
projected values are closest together -- the one place the paper's per-seed
sign claim could be an artifact of floating-point cancellation.  It also
reports the cancellation ratio of the closed form, so the reader can see that
the three traces do not nearly cancel.

    python3 -I scripts/verify_mismatch_identity.py --m52 <dir> --m54 <dir>

Unlike the prose and table audits, this one reads the encoder feature banks
and teacher banks, which run to tens of gigabytes and are not delivered with
the paper.  It needs the original M52 and M54 run directories.
"""
import argparse
import numpy as np

SUB = 2500
NEAR_TIE_SEED = 1701          # smallest projected |C - D| at the F3 reference

_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument('--m52', required=True,
                 help='M52 run directory (encoder banks, splits, C donors)')
_ap.add_argument('--m54', required=True, help='M54 run directory (R donors)')
args = _ap.parse_args()


def row_normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def load(seed):
    st = np.load(f'{args.m52}/encoder_prepared/{seed}/statistics.npz')
    ix = np.load(f'{args.m52}/prepared/splits/{seed}/state_indexes.npy')
    feat = np.load(f'{args.m52}/models/s{seed}_F3/features.npy', mmap_mode='r')
    bank = np.load(f'{args.m52}/encoder_prepared/{seed}/teacher_normalized.npy')
    z = np.clip((np.asarray(feat[ix], np.float32) - st['mean']) / st['sd'], -6, 6)
    return ix, row_normalize(z.astype(np.float64)), row_normalize(bank.astype(np.float64))


def donor_maps(seed, n):
    return {'D': np.arange(n),
            'C': np.load(f'{args.m52}/encoder_prepared/{seed}/C_donors.npy'),
            'R': np.load(f'{args.m54}/donors/{seed}/R_donors.npy')}


def closed_forms(A, T):
    """(raw, projected) from d x d traces only."""
    n = len(A)
    m = float(n) * (n - 1)
    P, X, S = A.T @ A, A.T @ T, T.T @ T
    raw = (float(np.sum(P * P)) - 2 * float(np.sum(X * X))
           + float(np.sum(S * S))) / m
    tr_p3 = float(np.sum((P @ P) * P))
    num = tr_p3 - 2 * float(np.sum(P * (X @ X.T))) + float(np.sum((X @ S) * X))
    return raw, 4.0 * num / (m * m), tr_p3, num


def direct_forms(A, T):
    """(raw, projected) by materializing the n x n residual."""
    n = len(A)
    m = float(n) * (n - 1)
    D = A @ A.T
    D -= T @ T.T
    np.fill_diagonal(D, 0.0)
    raw = float(np.sum(D * D)) / m
    projected = 4.0 * float(np.sum((D @ A) ** 2)) / (m * m)
    del D
    return raw, projected


print('part 1: every arm on a random subsample, seed 42')
ix, A_full, U = load(42)
rng = np.random.default_rng(0)
pick = np.sort(rng.choice(len(ix), SUB, replace=False))
A = A_full[pick]
maps = donor_maps(42, len(ix))
for arm, d in maps.items():
    # A permutation restricted to a subsample is not a permutation, so the
    # check uses the subsample's own rows under each donor map -- all the
    # identity needs: it is algebraic in any A and any T.
    T = U[d[pick]]
    raw_c, proj_c, _, _ = closed_forms(A, T)
    raw_d, proj_d = direct_forms(A, T)
    print(f'  {arm}: raw direct {raw_d:.12f} closed {raw_c:.12f} '
          f'rel {abs(raw_d - raw_c) / raw_d:.2e}')
    print(f'      projected direct {proj_d:.12e} closed {proj_c:.12e} '
          f'rel {abs(proj_d - proj_c) / proj_d:.2e}')
    assert abs(raw_d - raw_c) < 1e-9 * max(1.0, abs(raw_d)), 'raw closed form disagrees'
    assert abs(proj_d - proj_c) < 1e-9 * abs(proj_d), 'projected closed form disagrees'
del A, A_full, U

print(f'\npart 2: full bank, seed {NEAR_TIE_SEED}, the closest projected D/C pair')
ix, A, U = load(NEAR_TIE_SEED)
maps = donor_maps(NEAR_TIE_SEED, len(ix))
got = {}
for arm in ('D', 'C'):
    T = U[maps[arm]]
    raw_c, proj_c, tr_p3, num = closed_forms(A, T)
    raw_d, proj_d = direct_forms(A, T)
    got[arm] = (proj_c, proj_d)
    print(f'  {arm}: n {len(A)}  cancellation tr(P^3)/numerator '
          f'{abs(tr_p3) / abs(num):.2f}x')
    print(f'      projected direct {proj_d:.12e} closed {proj_c:.12e} '
          f'rel {abs(proj_d - proj_c) / proj_d:.2e}')
    assert abs(proj_d - proj_c) < 1e-12 * abs(proj_d), 'projected closed form disagrees'
gap_c = got['C'][0] - got['D'][0]
gap_d = got['C'][1] - got['D'][1]
print(f'  C - D: closed {gap_c:+.6e}  direct {gap_d:+.6e}  '
      f'(relative to D {gap_d / got["D"][1]:+.2e}); signs agree: '
      f'{np.sign(gap_c) == np.sign(gap_d)}')
assert np.sign(gap_c) == np.sign(gap_d), 'the near-tie sign is not reproducible'
print('\nCLOSED FORMS VERIFIED against the direct n x n definitions')
