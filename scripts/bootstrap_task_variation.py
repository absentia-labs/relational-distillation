"""Resample tasks and repetitions to put an interval on the benchmark win counts.

Pre-registered in data/TASK_VARIATION_PLAN.json before any of it ran. This
reads only locked score records that already ship with the paper, indexes no
test rows and fits nothing. The intervals describe how much the reported
counts depend on which of these 58 tasks are in the collection and on the five
paired repetitions; they are not a confirmatory test, and the paper selects
nothing with them.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = os.path.join(ROOT, "data", "TASK_VARIATION_PLAN.json")
TOL = 1e-9

# X beats Y when the direction-aware delta is positive. "selected_F" is the
# per-task validation-selected ordinary arm, read from the comparison record.
CONTRASTS = [
    ("C_vs_R", "C", "R"),
    ("C_vs_D", "C", "D"),
    ("D_vs_C", "D", "C"),
    ("C_vs_F3", "C", "F3"),
    ("D_vs_F3", "D", "F3"),
    ("R_vs_F3", "R", "F3"),
    ("C_vs_selected_F", "C", "selected_F"),
    ("D_vs_selected_F", "D", "selected_F"),
    ("R_vs_selected_F", "R", "selected_F"),
    # Added after the plan was registered, and declared as such in the
    # record: the shipped contrast table carries C against the frozen
    # encoder, so including it lets the two tables line up row for row.
    ("C_vs_C0", "C", "C0"),
]
# The comparison record carries these as *_gain_metric_units; each one is an
# independent check that this script's delta matches the shipped table.
RECORDED_GAINS = {"C_vs_D", "C_vs_R", "D_vs_F3", "R_vs_F3",
                  "D_vs_selected_F", "R_vs_selected_F"}


def read_scores(paths):
    """Per (task, arm) score vectors, ordered by a single global seed order."""
    rows = []
    for p in paths:
        with open(p, newline="") as fh:
            rows += list(csv.DictReader(fh))
    pairs = sorted({(r["split_seed"], r["encoder_seed"]) for r in rows})
    if len(pairs) != 5:
        sys.exit("expected five paired repetitions, found %d" % len(pairs))
    order = {p: i for i, p in enumerate(pairs)}
    direction, score = {}, {}
    for r in rows:
        key = (r["task"], r["arm"])
        if key not in score:
            score[key] = [None] * 5
        i = order[(r["split_seed"], r["encoder_seed"])]
        if score[key][i] is not None:
            sys.exit("duplicate score for %s at repetition %d" % (key, i))
        score[key][i] = float(r["score"])
        d = direction.setdefault(r["task"], r["metric_direction"])
        if d != r["metric_direction"]:
            sys.exit("conflicting metric direction for %s" % r["task"])
    for key, vals in score.items():
        if any(v is None for v in vals):
            sys.exit("missing repetition for %s" % (key,))
    return score, direction, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "TASK_VARIATION.json"))
    opts = ap.parse_args()

    with open(PLAN) as fh:
        plan = json.load(fh)
    if not plan.get("written_before_any_computation"):
        sys.exit("the plan does not claim to predate the computation")
    b_draws = int(plan["resampling"]["B"])
    seed = int(plan["resampling"]["seed"])
    # The quantiles are fixed here and the plan is checked against them.
    # The previous form looked like it parsed the plan, but `x and (2.5,
    # 97.5)` always yields the constants, so a plan declaring anything else
    # would have been computed as if it had declared these.
    declared = plan["resampling"]["interval"]
    if declared != "percentile, 2.5 and 97.5":
        sys.exit("the plan declares a different interval: %s" % declared)
    lo_q, hi_q = 2.5, 97.5

    score, direction, pairs = read_scores([
        os.path.join(ROOT, "data", "official_scores.csv"),
        os.path.join(ROOT, "data", "m54", "benchmark", "official_scores.csv")])

    with open(os.path.join(ROOT, "data", "m54", "benchmark",
                           "method_comparison.csv"), newline="") as fh:
        comparison = {r["task"]: r for r in csv.DictReader(fh)}
    tasks = sorted(comparison)
    if len(tasks) != 58:
        sys.exit("expected 58 tasks, found %d" % len(tasks))

    sign = np.array([1.0 if direction[t] == "max" else -1.0 for t in tasks])
    arms = sorted({a for _, a in score})
    bank = {a: np.array([score[(t, a)] for t in tasks]) for a in arms}

    # Cross-check 1: the per-task arm means must reproduce the shipped table.
    checks = []
    for a in arms:
        recorded = np.array([float(comparison[t]["%s_mean" % a]) for t in tasks])
        gap = float(np.max(np.abs(bank[a].mean(axis=1) - recorded)))
        checks.append(("%s_mean" % a, gap))
        if gap > TOL:
            sys.exit("%s_mean disagrees with method_comparison.csv by %.3g" % (a, gap))

    selected = [comparison[t]["selected_ordinary_arm"] for t in tasks]
    bank["selected_F"] = np.array(
        [score[(t, s)] for t, s in zip(tasks, selected)])

    rng = np.random.default_rng(seed)
    task_draw = rng.integers(0, len(tasks), size=(b_draws, len(tasks)))
    seed_draw = rng.integers(0, 5, size=(b_draws, len(tasks), 5))
    rows = np.arange(len(tasks))

    results = {}
    for name, x, y in CONTRASTS:
        delta = sign[:, None] * (bank[x] - bank[y])          # (58, 5)
        per_task = delta.mean(axis=1)

        # Cross-check 2: the per-task delta is the recorded gain.
        if name in RECORDED_GAINS:
            recorded = np.array(
                [float(comparison[t]["%s_gain_metric_units" % name]) for t in tasks])
            gap = float(np.max(np.abs(per_task - recorded)))
            checks.append(("%s_gain" % name, gap))
            if gap > TOL:
                sys.exit("%s gain disagrees by %.3g" % (name, gap))

        wins = int((per_task > 0).sum())
        drawn = delta[task_draw]                              # (B, 58, 5)
        two_level = (np.take_along_axis(drawn, seed_draw, axis=2)
                     .mean(axis=2) > 0).mean(axis=1)
        task_only = (per_task[task_draw] > 0).mean(axis=1)
        results[name] = {
            "better_arm_if_positive": x,
            "compared_against": y,
            "task_wins_out_of_58": wins,
            "win_fraction": wins / len(tasks),
            "two_level_ci": [float(np.percentile(two_level, lo_q)),
                             float(np.percentile(two_level, hi_q))],
            "task_only_ci": [float(np.percentile(task_only, lo_q)),
                             float(np.percentile(task_only, hi_q))],
            "two_level_width": float(np.percentile(two_level, hi_q)
                                     - np.percentile(two_level, lo_q)),
            "task_only_width": float(np.percentile(task_only, hi_q)
                                     - np.percentile(task_only, lo_q)),
            # The statistic is lattice-valued in steps of 1/58, so widths are
            # compared in whole tasks. Comparing the floats instead reports
            # last-bit percentile noise as a real difference.
            "two_level_width_tasks": int(round(
                (np.percentile(two_level, hi_q)
                 - np.percentile(two_level, lo_q)) * len(tasks))),
            "task_only_width_tasks": int(round(
                (np.percentile(task_only, hi_q)
                 - np.percentile(task_only, lo_q)) * len(tasks))),
            "two_level_median": float(np.median(two_level)),
            "share_of_draws_above_half": float((two_level > 0.5).mean()),
            "two_level_excludes_half": bool(
                np.percentile(two_level, lo_q) > 0.5
                or np.percentile(two_level, hi_q) < 0.5),
        }

    record = {
        "analysis": plan["analysis"],
        "plan": "data/TASK_VARIATION_PLAN.json",
        "tasks": len(tasks),
        "repetitions": ["%s/%s" % p for p in pairs],
        "arms_available": arms,
        "selected_ordinary_arm_counts": {
            a: selected.count(a) for a in sorted(set(selected))},
        "resampling": {"B": b_draws, "seed": seed, "percentiles": [lo_q, hi_q]},
        "contrasts": results,
        "contrasts_added_after_the_plan": {
            "C_vs_C0": "the shipped contrast table reports it, so the new "
                       "table lines up with it row for row"},
        "cross_checks": {"largest_disagreement_with_shipped_records":
                         max(g for _, g in checks), "checks_run": len(checks)},
        "width_comparison_in_whole_tasks": {
            name: r["two_level_width_tasks"] - r["task_only_width_tasks"]
            for name, r in results.items()},
        "two_level_is_wider_than_task_only": {
            name: r["two_level_width_tasks"] > r["task_only_width_tasks"]
            for name, r in results.items()},
        "two_level_is_narrower_than_task_only": {
            name: r["two_level_width_tasks"] < r["task_only_width_tasks"]
            for name, r in results.items()},
        "the_win_indicator_is_a_threshold": (
            "A win is 1[mean delta > 0], so resampling the five repetitions "
            "does not merely widen the interval: it pulls the win fraction "
            "toward one half, because a task whose delta is small and positive "
            "loses about half of its resampled copies. The two-level interval "
            "is therefore not centred on the observed count, by construction."),
        "share_of_draws_above_half_is_not_a_p_value":
            "It is the share of resampled task collections in which the arm "
            "wins more than half of the tasks. The tasks are two fixed suites, "
            "not independent draws from a population of assays, and these "
            "scores were inspected before this analysis existed.",
    }
    with open(opts.out, "w") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print("%d cross-checks against the shipped records agree to %.1e"
          % (len(checks), record["cross_checks"]
             ["largest_disagreement_with_shipped_records"]))
    for name, r in results.items():
        lo, hi = r["two_level_ci"]
        tlo, thi = r["task_only_ci"]
        print("  %-16s %2d/58 = %.3f   two-level [%.3f, %.3f]   tasks only "
              "[%.3f, %.3f]   %s"
              % (name, r["task_wins_out_of_58"], r["win_fraction"], lo, hi,
                 tlo, thi, "excludes 0.5" if r["two_level_excludes_half"] else
                 "includes 0.5"))
    print("wrote %s" % os.path.relpath(opts.out, ROOT))


if __name__ == "__main__":
    main()
