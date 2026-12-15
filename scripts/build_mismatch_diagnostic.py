#!/usr/bin/env python3
"""Measure the quantity the risk decomposition ranks donor assignments by.

\\Cref{thm:risk} says every donor assignment shares one variance-reduction
term and is ordered only by teacher mismatch after projection through
supervised curvature and the prediction metric.  The paper so far reports the
predicted *outcome* ordering; this script measures the *ranking variable*
itself, so the mechanism is tested and not only its consequence.

For a reference student solution with row-normalized features $a_i$ and
teacher rows $u_i$, the full-bank guidance loss at assignment $\\pi$ is

    L(pi) = (1/m) sum_{i != j} ( a_i^T a_j - u_{pi(i)}^T u_{pi(j)} )^2 ,
    m = n(n-1),

which is the empirical analogue of $\\|\\delta_P\\|^2$ at that reference: the
residual between the assignment's relational target and the relation vector
the reference solution already attains.  Rows are unit norm, so both Grams
have unit diagonal and the diagonal contributes nothing; expanding and using
the trace identities gives the exact O(n d^2) form

    L(pi) = ( ||A^T A||_F^2 - 2 ||A^T T_pi||_F^2 + ||T^T T||_F^2 ) / m .

Two of those three terms are permutation invariant: every assignment reorders
the *same* teacher bank, so ||T^T T||_F^2 is identical across arms, and
||A^T A||_F^2 does not involve the assignment at all.  The whole ordering is
therefore carried by the cross-alignment term ||A^T T_pi||_F^2, which this
script reports alongside the mismatch.

The unprojected form ignores the relation Jacobian, and
\\cref{thm:risk} does not.  Writing $J_A=\\partial r/\\partial A$ for the
Jacobian of the relation map in the features themselves, the assignment's
contribution to the risk is carried by $J_A^\\top\\delta_P$, and with
$\\Delta_\\pi=AA^\\top-T_\\pi T_\\pi^\\top$ (exactly hollow, because both Grams
have unit diagonal)

    ||J_A^T delta_P||^2 = 4 ||Delta_pi A||_F^2 / m^2 ,

which the same trace identities evaluate in O(n d^2) as

    4 ( tr(P^3) - 2 tr(P X X^T) + tr(X S X^T) ) / m^2 ,
    P = A^T A,  X = A^T T_pi,  S = T^T T .

Here only S is permutation invariant, so the projected ordering is not a
relabelling of the unprojected one.  This is the ranking variable of
\\cref{thm:risk} when the features are treated as the free parameters, the
supervised curvature and prediction metric are isotropic, and alpha is small;
the encoder Jacobian, the true curvature and the true metric are still not
formed.

Everything read here is training-side: adapted/frozen encoder features over
each seed's fit states, the standardized teacher bank, and the stored donor
permutations.  No validation or test label, split or prediction is touched.

    python3 -I scripts/build_mismatch_diagnostic.py --m52 <dir> --m54 <dir>
"""
import argparse
import json
import os
import time

import numpy as np

FEATURE_Z_CLIP = 6.0
ROW_EPS = 1e-6

# Reference solutions the mismatch is measured at.  F3 is ordinary adaptation
# at the guided arms' own learning rate, i.e. the supervised solution the
# decomposition expands around; C0 is the frozen foundation, before adaptation.
REFERENCES = [("F3", "models/s{seed}_F3/features.npy"),
              ("C0", "base/features.npy")]

ARM_LABEL = {"D": "D (same molecule)", "C": "C (structure-assigned)",
             "S": "S (random single cycle)", "R": "R (cycle-matched random)"}
ARM_ORDER = ["D", "C", "S", "R"]
# The projected statistic is ~1e-7; the table prints it at this scale.
PROJECTED_SCALE = 1e7


def row_normalize(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, ROW_EPS)


def student_rows(path, state_indexes, mean, sd):
    """The exact tensor the guidance loss sees: standardize, clip, row-normalize."""
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    z = np.clip((np.asarray(raw[state_indexes], np.float32) - mean) / sd,
                -FEATURE_Z_CLIP, FEATURE_Z_CLIP)
    return row_normalize(z.astype(np.float64))


def donors(m52, m54, seed, arm, n):
    if arm == "D":
        return np.arange(n)
    if arm == "R":
        path = os.path.join(m54, "donors", str(seed), "R_donors.npy")
    else:
        path = os.path.join(m52, "encoder_prepared", str(seed), arm + "_donors.npy")
    d = np.load(path, allow_pickle=False)
    assert d.shape == (n,) and np.array_equal(np.sort(d), np.arange(n)), \
        "donor map is not a permutation of the fit states: " + path
    return d


def frob_sq(x):
    return float(np.sum(x * x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m52", required=True)
    ap.add_argument("--m54", required=True)
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()

    seeds = [42, 117, 709, 1701, 9001]
    records = []
    for seed in seeds:
        prep = os.path.join(a.m52, "encoder_prepared", str(seed))
        stats = np.load(os.path.join(prep, "statistics.npz"), allow_pickle=False)
        mean, sd = stats["mean"], stats["sd"]
        state_indexes = np.load(os.path.join(a.m52, "prepared", "splits", str(seed),
                                             "state_indexes.npy"), allow_pickle=False)
        bank = np.load(os.path.join(prep, "teacher_normalized.npy"), allow_pickle=False)
        n = len(state_indexes)
        assert bank.shape[0] == n, "teacher bank and fit states differ"
        m = float(n) * (n - 1)
        teacher = row_normalize(bank.astype(np.float64))
        # Permutation-invariant teacher term, computed once per seed.
        tt = frob_sq(teacher.T @ teacher)

        gram_t = teacher.T @ teacher          # S = T^T T, permutation invariant

        sim = np.load(os.path.join(prep, "similarity.npy"), mmap_mode="r",
                      allow_pickle=False)
        for ref_name, ref_template in REFERENCES:
            path = os.path.join(a.m52, ref_template.format(seed=seed))
            A = student_rows(path, state_indexes, mean, sd)
            setup = time.perf_counter()
            gram_s = A.T @ A                  # P = A^T A
            aa = frob_sq(gram_s)
            tr_p3 = float(np.sum((gram_s @ gram_s) * gram_s))
            setup_seconds = time.perf_counter() - setup
            for arm in ARM_ORDER:
                t0 = time.perf_counter()
                d = donors(a.m52, a.m54, seed, arm, n)
                X = A.T @ teacher[d]
                cross = frob_sq(X)
                mismatch = (aa - 2.0 * cross + tt) / m
                projected = 4.0 * (tr_p3
                                   - 2.0 * float(np.sum(gram_s * (X @ X.T)))
                                   + float(np.sum((X @ gram_t) * X))) / (m * m)
                # Wall time to rank one donor map at one reference, which is
                # what a practitioner would pay instead of an encoder fit.
                seconds = time.perf_counter() - t0
                tan = (1.0 if arm == "D"
                       else float(np.mean(sim[np.arange(n), d])))
                records.append({"seed": seed, "reference": ref_name, "arm": arm,
                                "fit_states": n, "ranking_seconds": seconds,
                                "reference_setup_seconds": setup_seconds,
                                "mismatch_per_pair": mismatch,
                                "projected_mismatch": projected,
                                "cross_alignment": cross / m,
                                "student_term": aa / m, "teacher_term": tt / m,
                                "mean_donor_tanimoto": tan})
                print(f"seed {seed} ref {ref_name} arm {arm}: "
                      f"mismatch/pair {mismatch:.6f} "
                      f"projected {projected:.6e} tanimoto {tan:.4f}", flush=True)

    # Aggregate across seeds, and check the ordering the theory predicts.
    # Both statistics get the same treatment, so the projected column is held
    # to exactly the checks the unprojected one already passed.
    def get(ref_name, seed, arm, field):
        return next(r[field] for r in records if r["reference"] == ref_name
                    and r["seed"] == seed and r["arm"] == arm)

    summary = {}
    for ref_name, _ in REFERENCES:
        rows = {}
        for arm in ARM_ORDER:
            vals = [r["mismatch_per_pair"] for r in records
                    if r["reference"] == ref_name and r["arm"] == arm]
            pvals = [r["projected_mismatch"] for r in records
                     if r["reference"] == ref_name and r["arm"] == arm]
            tans = [r["mean_donor_tanimoto"] for r in records
                    if r["reference"] == ref_name and r["arm"] == arm]
            rows[arm] = {"mismatch_mean": float(np.mean(vals)),
                         "mismatch_min": float(np.min(vals)),
                         "mismatch_max": float(np.max(vals)),
                         "projected_mean": float(np.mean(pvals)),
                         "projected_min": float(np.min(pvals)),
                         "projected_max": float(np.max(pvals)),
                         "donor_tanimoto_mean": float(np.mean(tans)),
                         "seeds": len(vals)}
        block = {"arms": rows}
        for field, tag in (("mismatch_per_pair", ""),
                           ("projected_mismatch", "projected_")):
            mean_key = "mismatch_mean" if not tag else "projected_mean"
            block[tag + "ascending_order"] = sorted(
                ARM_ORDER, key=lambda k: rows[k][mean_key])
            block[tag + "D_lowest_in_every_seed"] = all(
                min(((arm, get(ref_name, sd, arm, field)) for arm in ARM_ORDER),
                    key=lambda kv: kv[1])[0] == "D" for sd in seeds)
            block[tag + "C_below_R_in_every_seed"] = all(
                get(ref_name, sd, "C", field) < get(ref_name, sd, "R", field)
                for sd in seeds)
            d = rows["D"][mean_key]
            c = rows["C"][mean_key]
            r_ = rows["R"][mean_key]
            s_ = rows["S"][mean_key]
            block[tag + "C_over_D_pct"] = 100.0 * (c - d) / d
            block[tag + "R_over_C_pct"] = 100.0 * (r_ - c) / c
            block[tag + "R_vs_S_relative_gap"] = abs(r_ - s_) / min(r_, s_)
        # Kept under the old names so earlier readers of this JSON still work.
        block["ascending_mismatch_order"] = block["ascending_order"]
        block["D_lowest_in_every_seed"] = block["D_lowest_in_every_seed"]
        block["C_below_R_in_every_seed"] = block["C_below_R_in_every_seed"]
        summary[ref_name] = block

    out_json = os.path.join(a.out, "m54_mismatch.json")
    with open(out_json, "w") as fh:
        json.dump({"records": records, "summary": summary,
                   "definition": {
                       "mismatch_per_pair": "off-diagonal full-bank guidance "
                           "loss per pair at the stated reference; the "
                           "empirical analogue of ||delta_P||^2, unprojected",
                       "projected_mismatch": "||J_A^T delta_P||^2 with "
                           "J_A = d r / d A the relation Jacobian in the "
                           "features; equals 4||(AA^T - T_pi T_pi^T)A||_F^2/m^2",
                   },
                   "test_or_validation_data_used": False}, fh, indent=1,
                  sort_keys=True)

    # Table: both statistics at both references.  The projected column is
    # reported at a fixed scale so the four arms stay separable in print.
    scale = PROJECTED_SCALE
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{At ordinary adaptation F3}"
             r"& \multicolumn{2}{c}{At frozen CheMeleon C0} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Assignment & Raw & Projected & Raw & Projected \\",
             r"\midrule"]
    for arm in ARM_ORDER:
        f3 = summary["F3"]["arms"][arm]
        c0 = summary["C0"]["arms"][arm]
        lines.append(" & ".join(
            [ARM_LABEL[arm],
             f"{f3['mismatch_mean']:.5f}", f"{f3['projected_mean'] * scale:.4f}",
             f"{c0['mismatch_mean']:.5f}", f"{c0['projected_mean'] * scale:.4f}"])
            + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out_tex = os.path.join(a.out, "m54_mismatch.tex")
    with open(out_tex, "w") as fh:
        fh.write("% Generated by scripts/build_mismatch_diagnostic.py -- do not edit.\n")
        fh.write("\n".join(lines) + "\n")

    for ref_name, _ in REFERENCES:
        b = summary[ref_name]
        for tag, name in (("", "raw"), ("projected_", "projected")):
            print(f"\n[{ref_name} | {name}] order {b[tag + 'ascending_order']}"
                  f"  D lowest every seed {b[tag + 'D_lowest_in_every_seed']}"
                  f"  C<R every seed {b[tag + 'C_below_R_in_every_seed']}")
            print(f"    C over D {b[tag + 'C_over_D_pct']:+.2f}%"
                  f"  R over C {b[tag + 'R_over_C_pct']:+.2f}%"
                  f"  |R-S|/min {b[tag + 'R_vs_S_relative_gap']:.2e}")
    print("\nwrote", out_json, "and", out_tex)


if __name__ == "__main__":
    main()
