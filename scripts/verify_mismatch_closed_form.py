"""Check the O(n d^2) mismatch closed forms against their O(n^2) definitions.

scripts/verify_mismatch_identity.py runs the same check on the executed
banks, which are tens of gigabytes and are not delivered. This one runs the
algebra on small random inputs, so a reader holding only the package can
confirm that the closed forms the paper measures are the quantities it
defines. It verifies the mathematics, not the measurement.

For row-normalized A (n x d) and teacher rows T = U[pi] (n x e), write
P = A^T A, X = A^T T and S = T^T T. With m = n(n-1) and
Delta = A A^T - T T^T, which is hollow because both Grams have unit
diagonal, the two statistics are

  raw        L(pi)            = ||Delta||_F^2 / m
                              = (||P||_F^2 - 2||X||_F^2 + ||S||_F^2) / m
  projected  ||J_A^T delta||^2 = 4 ||Delta A||_F^2 / m^2
                              = 4 (tr P^3 - 2 tr(P X X^T) + tr(X S X^T)) / m^2

The right-hand sides cost O(n d^2 + n d e); the left-hand sides materialize
an n x n matrix. They must agree to floating-point.

    python3 -I scripts/verify_mismatch_closed_form.py
"""

import argparse
import json
import sys

import numpy as np

# Shapes chosen to exercise the asymmetric case the paper is in: a wider
# student than teacher (2,048 against 512), plus a square and a narrow case.
CASES = [(120, 16, 6), (90, 10, 10), (150, 7, 23), (64, 32, 8)]
TOLERANCE = 1e-10


def row_normalize(x, floor=1e-6):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), floor)


def direct(a, t):
    """The definitions, materializing the n x n difference of Grams."""
    n = len(a)
    m = n * (n - 1)
    delta = a @ a.T - t @ t.T
    off = delta.copy()
    np.fill_diagonal(off, 0.0)                       # the sum excludes i = j
    return (float(np.sum(off ** 2) / m),
            float(4.0 * np.sum((delta @ a) ** 2) / m ** 2))


def closed_form(a, t):
    """The O(n d^2) forms the paper measures."""
    n = len(a)
    m = n * (n - 1)
    p, x, s = a.T @ a, a.T @ t, t.T @ t
    raw = (np.sum(p ** 2) - 2 * np.sum(x ** 2) + np.sum(s ** 2)) / m
    proj = 4.0 * (np.trace(p @ p @ p)
                  - 2 * np.trace(p @ x @ x.T)
                  + np.trace(x @ s @ x.T)) / m ** 2
    return float(raw), float(proj)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=2601)
    ap.add_argument("--json", action="store_true", help="print the record only")
    opts = ap.parse_args()

    rng = np.random.default_rng(opts.seed)
    rows, worst = [], 0.0
    for n, d, e in CASES:
        a = row_normalize(rng.standard_normal((n, d)))
        u = row_normalize(rng.standard_normal((n, e)))
        for label, t in (("identity", u), ("permuted", u[rng.permutation(n)])):
            want = direct(a, t)
            got = closed_form(a, t)
            rel = [abs(g - w) / max(abs(w), 1e-12) for g, w in zip(got, want)]
            worst = max(worst, *rel)
            rows.append({"n": n, "student_dim": d, "teacher_dim": e,
                         "assignment": label,
                         "raw_relative_error": rel[0],
                         "projected_relative_error": rel[1]})
            # A permutation must leave the teacher's own Gram energy alone.
            if label == "permuted":
                rows[-1]["teacher_energy_is_permutation_invariant"] = bool(
                    abs(np.sum((u.T @ u) ** 2) - np.sum((t.T @ t) ** 2))
                    <= 1e-8 * np.sum((u.T @ u) ** 2))

    record = {"cases": rows, "tolerance": TOLERANCE,
              "largest_relative_error": worst,
              "seed": opts.seed,
              "status": "PASS" if worst <= TOLERANCE else "FAIL",
              "scope": "The algebra of the closed forms, on random inputs. "
                       "The executed-bank measurement is checked separately "
                       "by scripts/verify_mismatch_identity.py, which needs "
                       "the undelivered run directories."}
    if opts.json:
        print(json.dumps(record, indent=2))
    else:
        for r in rows:
            print("  n=%-4d d=%-3d e=%-3d %-9s raw %.1e  projected %.1e"
                  % (r["n"], r["student_dim"], r["teacher_dim"],
                     r["assignment"], r["raw_relative_error"],
                     r["projected_relative_error"]))
        inv = [r for r in rows if "teacher_energy_is_permutation_invariant" in r]
        print("permutation leaves the teacher Gram energy fixed in all %d "
              "permuted cases: %s"
              % (len(inv), all(r["teacher_energy_is_permutation_invariant"]
                               for r in inv)))
        print("largest relative error %.2e over %d cases, tolerance %.0e"
              % (worst, len(rows), TOLERANCE))
    if worst > TOLERANCE:
        sys.exit("the closed forms disagree with the definitions")
    print("CLOSED FORMS AGREE WITH THE DEFINITIONS")


if __name__ == "__main__":
    main()
