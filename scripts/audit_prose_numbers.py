#!/usr/bin/env python3
"""Re-derive every number the body prose states, from the locked records.

Tables and figures in this paper are machine-generated, so they cannot drift.
Sentences can.  This script restates each numeric claim made in the abstract,
introduction and results as an assertion against the M54 benchmark and
transfer records, and fails if any of them no longer holds.  It computes
nothing the paper does not claim, and it reads no file the paper does not
already cite.

Conventions, confirmed against every figure the records contain:
  * a relative gain is  (reference - candidate) / reference,  the reference
    being the second arm named in the contrast;
  * "improves N of 58" counts tasks whose five-repetition mean beats the
    per-task validation-selected ordinary arm, in that task's own direction;
  * "closes X% of the gap" is  (F3 - arm) / (F3 - T)  on macro transfer score.

    python3 -I scripts/audit_prose_numbers.py [--m54 <dir>]

The records it needs are delivered with the paper in `data/m54/`, so this
runs from a fresh unpack with nothing else installed.  Point --m54 at the
original run directory to audit against that instead.
"""
import argparse
import csv
import json
import os
import re

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_RECORDS = os.path.join(PACKAGE, "data", "m54")

# Body numbers no delivered record pins, and why. They are counts of inputs
# or of the model, not results, and the records that fix them are the run
# archives rather than anything in this package.
NOT_RE_DERIVABLE = {
    "8,714,240 encoder parameters": "a property of the CheMeleon checkpoint",
    "5,326 released ExpansionRx training rows": "an organizer input count",
    "222--5,128 endpoint context sizes": "organizer input counts",
    "643 unique new transfer TabPFN fits": "recorded in the M54 run archive",
}
from statistics import fmean

CLASSIFICATION_METRICS = {"pr_auc", "roc_auc", "accuracy", "mcc",
                          "balanced_accuracy", "average_precision"}

FAILURES = []
CHECKS = [0]


def claim(label, got, want, tol):
    """Record one claim of the paper against what the records give."""
    CHECKS[0] += 1
    ok = abs(got - want) <= tol
    if not ok:
        FAILURES.append(f"{label}: paper says {want}, records give {got}")
    print(f"{'ok  ' if ok else 'FAIL'}  {label}: {got} vs stated {want}")


def better(value, reference, direction):
    return value < reference if direction == "min" else value > reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m54", default=os.environ.get("M54_RUN", PACKAGE_RECORDS),
                    help="M54 records; defaults to data/m54 in this package, "
                         "or to $M54_RUN")
    a = ap.parse_args()
    with open(os.path.join(a.m54, "benchmark/method_comparison.csv")) as fh:
        rows = list(csv.DictReader(fh))
    with open(os.path.join(a.m54, "benchmark/cliff_comparison.csv")) as fh:
        cliff = list(csv.DictReader(fh))
    with open(os.path.join(a.m54, "transfer/M54_transfer_results.json")) as fh:
        tj = json.load(fh)
    assert len(rows) == 58 and len(cliff) == 30, "record shape changed"

    def value(r, arm):
        return float(r[(r["selected_ordinary_arm"] if arm == "selF" else arm) + "_mean"])

    def wins(cand, base, subset=None):
        rs = rows if subset is None else [r for r in rows if r["suite"] == subset]
        return sum(1 for r in rs
                   if better(value(r, cand), value(r, base), r["metric_direction"]))

    print("== benchmark task-win counts (58 tasks, 30 MoleculeACE)")
    claim("C improves over selected-F", wins("C", "selF"), 42, 0)
    claim("D improves over selected-F", wins("D", "selF"), 45, 0)
    claim("R improves over selected-F", wins("R", "selF"), 26, 0)
    claim("C improves over C0", wins("C", "C0"), 44, 0)
    claim("C beats R head to head", wins("C", "R"), 40, 0)
    claim("C beats D head to head", wins("C", "D"), 24, 0)
    claim("C beats D on MoleculeACE", wins("C", "D", "moleculeace"), 9, 0)
    claim("C loses to D (58 minus the above)", 58 - wins("C", "D"), 34, 0)

    print("\n== MoleculeACE task-averaged RMSE (30 datasets)")
    ace = [r for r in rows if r["suite"] == "moleculeace"]
    mean_of = {arm: fmean(float(r[arm + "_mean"]) for r in ace)
               for arm in ("C0", "F1", "F3", "C", "S", "B", "D", "R")}
    sel = fmean(float(r[r["selected_ordinary_arm"] + "_mean"]) for r in ace)
    claim("D MoleculeACE RMSE", round(mean_of["D"], 4), 0.6443, 0)
    claim("R MoleculeACE RMSE", round(mean_of["R"], 4), 0.6486, 0)
    claim("F3 MoleculeACE RMSE", round(mean_of["F3"], 4), 0.6474, 0)
    claim("S MoleculeACE RMSE", round(mean_of["S"], 4), 0.6471, 0)
    claim("selected-F MoleculeACE RMSE", round(sel, 4), 0.6477, 0)
    claim("D is the lowest arm", min(mean_of, key=mean_of.get) == "D", True, 0)
    claim("R is worse than F3", mean_of["R"] > mean_of["F3"], True, 0)
    claim("D reduction vs selected-F, %", 100 * (sel - mean_of["D"]) / sel, 0.52, 0.005)
    claim("C reduction vs selected-F, %", 100 * (sel - mean_of["C"]) / sel, 0.25, 0.005)

    print("\n== activity-cliff RMSE (30 MoleculeACE datasets)")
    cl = {arm: fmean(float(r[arm + "_cliff_rmse_mean"]) for r in cliff)
          for arm in ("F3", "C", "D", "R")}
    # The body quotes the cliff gains against the same validation-selected
    # comparator as the overall gains, so both are re-derived against it;
    # the fixed-F3 pair the body gives in parentheses is pinned too.
    selected_of = {r["task"]: r["selected_ordinary_arm"] for r in rows}
    cl_sel = fmean(float(r[selected_of[r["task"]] + "_cliff_rmse_mean"])
                   for r in cliff)
    claim("D cliff reduction vs selected-F, %",
          100 * (cl_sel - cl["D"]) / cl_sel, 0.77, 0.005)
    claim("C cliff reduction vs selected-F, %",
          100 * (cl_sel - cl["C"]) / cl_sel, 0.57, 0.005)
    claim("D cliff reduction vs F3, %", 100 * (cl["F3"] - cl["D"]) / cl["F3"], 0.64, 0.005)
    claim("C cliff reduction vs F3, %", 100 * (cl["F3"] - cl["C"]) / cl["F3"], 0.44, 0.005)
    claim("R cliff penalty vs F3, %", 100 * (cl["R"] - cl["F3"]) / cl["F3"], 0.26, 0.005)
    claim("D wins cliff datasets vs F3",
          sum(1 for r in cliff
              if float(r["D_cliff_rmse_mean"]) < float(r["F3_cliff_rmse_mean"])), 25, 0)
    claim("D wins cliff datasets vs selected-F",
          sum(1 for r in cliff
              if float(r["D_cliff_rmse_mean"])
              < float(r[selected_of[r["task"]] + "_cliff_rmse_mean"])), 25, 0)

    print("\n== transfer, raw nMAE (nine endpoints, five paired repetitions)")
    raw = tj["analyses"]["primary__raw_nMAE"]
    strict = tj["analyses"]["strict_scaffold_diagnostic__raw_nMAE"]
    org = tj["analyses"]["primary__organizer_scale_RAE"]
    m, c = raw["macro_scores"], raw["comparisons"]

    def rel(key, analysis):
        comp = analysis["comparisons"][key]
        base = analysis["macro_scores"][key.split("_vs_")[1]]
        return 100 * comp["absolute_gain_positive_favors_first_arm"] / base

    claim("T macro nMAE", round(m["T"], 5), 1.05444, 0)
    claim("C macro nMAE", round(m["C"], 5), 1.11289, 0)
    claim("transfer arms in the ladder", len(m), 7, 0)
    claim("students the teacher leads", len(m) - 1, 6, 0)
    claim("R is the worst of the seven arms",
          max(m, key=m.get) == "R", True, 0)
    claim("C over R, %", rel("C_vs_R", raw), 1.72, 0.005)
    claim("C over R on the scaffold-disjoint cohort, %", rel("C_vs_R", strict), 2.07, 0.005)
    claim("C over R on the organizer scale, %", rel("C_vs_R", org), 2.31, 0.005)
    claim("C over R endpoints won", c["C_vs_R"]["endpoint_wins"], 8, 0)
    claim("C over C0, absolute", round(c["C_vs_C0"]["absolute_gain_positive_favors_first_arm"], 5), 0.01515, 0)
    claim("C over C0, %", rel("C_vs_C0", raw), 1.34, 0.005)
    claim("C over F3, absolute", round(c["C_vs_F3"]["absolute_gain_positive_favors_first_arm"], 5), 0.01417, 0)
    claim("C over F3, %", rel("C_vs_F3", raw), 1.26, 0.005)
    claim("D over F3, absolute", round(c["D_vs_F3"]["absolute_gain_positive_favors_first_arm"], 5), 0.01323, 0)
    claim("D over F3, %", rel("D_vs_F3", raw), 1.17, 0.005)
    # app:taskresults quotes this interval to six places. It carried the
    # superseded M53 endpoints for one revision, so it is pinned here.
    _dlo, _dhi = c["D_vs_F3"]["scaffold_only_95pct_percentile"]
    claim("D over F3 scaffold-only interval, low", round(_dlo, 6), 0.007511, 0)
    claim("D over F3 scaffold-only interval, high", round(_dhi, 6), 0.018861, 0)
    claim("D over F3 gains positive in every repetition",
          all(g > 0 for g in c["D_vs_F3"]["paired_repetition_gains"]), True, 0)
    claim("C minus D, absolute", round(c["C_vs_D"]["absolute_gain_positive_favors_first_arm"], 5), 0.00094, 0)
    claim("C minus D, %", rel("C_vs_D", raw), 0.08, 0.005)
    # The two raw-scale cells where C's point estimate leads D, which
    # sec:q2 now names rather than summarizing as "three of four".
    claim("C minus D on the scaffold-disjoint cohort, %",
          rel("C_vs_D", strict), 0.32, 0.005)
    claim("D ahead of C on both organizer cohorts",
          rel("C_vs_D", org) < 0
          and rel("C_vs_D", tj["analyses"][
              "strict_scaffold_diagnostic__organizer_scale_RAE"]) < 0, True, 0)
    claim("C behind T, %", -rel("C_vs_T", raw), 5.54, 0.005)
    claim("C behind T on the scaffold-disjoint cohort, %", -rel("C_vs_T", strict), 4.98, 0.005)
    gap = m["F3"] - m["T"]
    claim("C closes the teacher gap, %", 100 * c["C_vs_F3"]["absolute_gain_positive_favors_first_arm"] / gap, 19.5, 0.05)
    claim("D closes the teacher gap, %", 100 * c["D_vs_F3"]["absolute_gain_positive_favors_first_arm"] / gap, 18.2, 0.05)
    og = org["macro_scores"]["F3"] - org["macro_scores"]["T"]
    claim("C closes the teacher gap, organizer scale, %",
          100 * org["comparisons"]["C_vs_F3"]["absolute_gain_positive_favors_first_arm"] / og, 17.7, 0.05)
    claim("D closes the teacher gap, organizer scale, %",
          100 * org["comparisons"]["D_vs_F3"]["absolute_gain_positive_favors_first_arm"] / og, 39.1, 0.05)
    # The range the abstract, introduction and README all quote.
    gap_shares = [
        100 * c["C_vs_F3"]["absolute_gain_positive_favors_first_arm"] / gap,
        100 * c["D_vs_F3"]["absolute_gain_positive_favors_first_arm"] / gap,
        100 * org["comparisons"]["C_vs_F3"][
            "absolute_gain_positive_favors_first_arm"] / og,
        100 * org["comparisons"]["D_vs_F3"][
            "absolute_gain_positive_favors_first_arm"] / og]
    claim("C wins endpoints against D, raw", c["C_vs_D"]["endpoint_wins"], 5, 0)
    claim("C wins endpoints against D, organizer", org["comparisons"]["C_vs_D"]["endpoint_wins"], 3, 0)

    print("\n== crossed repetition-scaffold intervals quoted in the prose")
    for key, analysis, want in (("C_vs_D", raw, [-0.00846, 0.01054]),
                                ("C_vs_D", org, [-0.01488, 0.00089]),
                                ("C_vs_C0", raw, [0.00292, 0.02788]),
                                ("C_vs_F3", raw, [0.00648, 0.02249]),
                                ("D_vs_F3", raw, [0.00374, 0.02291]),
                                ("D_vs_F3", org, [0.00335, 0.02008]),
                                ("C_vs_R", raw, [0.00693, 0.03245])):
        lo, hi = analysis["comparisons"][key]["crossed_repetition_scaffold_95pct_percentile"]
        scale = "raw" if analysis is raw else "organizer"
        claim(f"{key} interval low, {scale}", round(lo, 5), want[0], 0)
        claim(f"{key} interval high, {scale}", round(hi, 5), want[1], 0)
    claim("C minus D raw interval straddles zero",
          c["C_vs_D"]["crossed_repetition_scaffold_95pct_percentile"][0] < 0
          < c["C_vs_D"]["crossed_repetition_scaffold_95pct_percentile"][1], True, 0)
    claim("C over R interval excludes zero",
          c["C_vs_R"]["crossed_repetition_scaffold_95pct_percentile"][0] > 0, True, 0)
    claim("C behind T interval excludes zero, raw",
          c["C_vs_T"]["crossed_repetition_scaffold_95pct_percentile"][1] < 0, True, 0)
    claim("C behind T interval excludes zero, organizer",
          org["comparisons"]["C_vs_T"]["crossed_repetition_scaffold_95pct_percentile"][1] < 0,
          True, 0)
    claim("C over F3 organizer interval straddles zero",
          org["comparisons"]["C_vs_F3"]["crossed_repetition_scaffold_95pct_percentile"][0] < 0,
          True, 0)

    print("\n== summary ranges in the abstract, introduction and conclusion")
    claim("C reduces transfer error vs F3, raw, %", rel("C_vs_F3", raw), 1.26, 0.005)
    claim("D reduces transfer error vs F3, raw, %", rel("D_vs_F3", raw), 1.17, 0.005)
    claim("largest guided reduction over F3, either scale, %",
          max(rel(k, an) for k in ("C_vs_F3", "D_vs_F3") for an in (raw, org)),
          1.60, 0.005)
    adapted = [k for k in m if k not in ("T", "C0")]
    best_raw = min(100 * (m[k] - m["T"]) / m["T"] for k in adapted)
    om = org["macro_scores"]
    best_org = min(100 * (om[k] - om["T"]) / om["T"]
                   for k in adapted if k in om)
    claim("best adapted arm trails T, raw, %", best_raw, 5.54, 0.005)
    claim("best adapted arm trails T, organizer, %", best_org, 2.59, 0.005)
    claim("T leads every arm on the raw scale", min(m, key=m.get) == "T", True, 0)
    claim("T leads every arm on the organizer scale", min(om, key=om.get) == "T", True, 0)

    print("\n== mismatch diagnostic quoted in the results")
    with open(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "tables/m54_mismatch.json")) as fh:
        mm = json.load(fh)["summary"]["F3"]
    claim("projected C over D, %", mm["projected_C_over_D_pct"], 0.25, 0.005)
    claim("projected R over C, %", mm["projected_R_over_C_pct"], 1.71, 0.005)
    claim("raw C over D, %", mm["C_over_D_pct"], 17.63, 0.005)
    claim("raw R over C, %", mm["R_over_C_pct"], 44.58, 0.005)
    claim("projected C below R in every seed",
          mm["projected_C_below_R_in_every_seed"], True, 0)
    claim("projected D not lowest in every seed",
          mm["projected_D_lowest_in_every_seed"], False, 0)

    print("\n== counts and descriptive statistics stated in the body")
    with open(os.path.join(PACKAGE, "data/official_scores.csv")) as fh:
        official = list(csv.DictReader(fh))
    pairs = {(r["arm"], r["split_seed"]) for r in official}
    seeds = {r["split_seed"] for r in official}
    arms = {r["arm"] for r in official}
    claim("M52 benchmark TabPFN fits", len(official), 1740, 0)
    claim("M52 shared encoder fits (adapted arms x seeds)",
          (len(arms) - 1) * len(seeds), 25, 0)
    claim("split seeds", len(seeds), 5, 0)
    suites = [r["suite"] for r in rows]
    claim("MoleculeACE tasks", suites.count("moleculeace"), 30, 0)
    claim("Polaris/TDC tasks", suites.count("polaris"), 28, 0)
    kinds = [r["main_metric"] in CLASSIFICATION_METRICS for r in rows]
    claim("classification tasks", sum(kinds), 11, 0)
    claim("regression tasks", len(kinds) - sum(kinds), 47, 0)

    with open(os.path.join(PACKAGE, "data/M52_DONOR_CYCLE_AUDIT.json")) as fh:
        donor = json.load(fh)["records"]
    c_rows = [r for r in donor if r["arm"] == "C"]
    s_rows = [r for r in donor if r["arm"] == "S"]
    claim("C donor Tanimoto, lowest seed",
          min(r["mean_Tanimoto_from_receipt"] for r in c_rows), 0.608, 0.0005)
    claim("C donor Tanimoto, highest seed",
          max(r["mean_Tanimoto_from_receipt"] for r in c_rows), 0.611, 0.0005)
    claim("random donor Tanimoto, lowest seed",
          min(r["mean_Tanimoto_from_receipt"] for r in s_rows), 0.116, 0.0005)
    claim("random donor Tanimoto, highest seed",
          max(r["mean_Tanimoto_from_receipt"] for r in s_rows), 0.117, 0.0005)
    claim("C states in reciprocal pairs, lowest seed, %",
          100 * min(r["reciprocal_state_fraction"] for r in c_rows), 80.2, 0.05)
    claim("C states in reciprocal pairs, highest seed, %",
          100 * max(r["reciprocal_state_fraction"] for r in c_rows), 80.7, 0.05)
    claim("S is one cycle in every seed",
          all(r["cycles"] == 1 for r in s_rows), True, 0)
    claim("fit states per repetition, roughly",
          fmean(r["states"] for r in c_rows) / 100, 126, 1)

    with open(os.path.join(PACKAGE, "data/M53_results.json")) as fh:
        m53 = json.load(fh)
    claim("M53 transfer TabPFN fits",
          int(m53["test_lock"].split("_")[1]), 180, 0)
    claim("ExpansionRx primary test rows",
          m53["primary"]["test_rows"], 2282, 0)
    claim("scaffold-disjoint diagnostic test rows",
          m53["strict_scaffold_diagnostic"]["test_rows"], 1649, 0)
    claim("total TabPFN fits across the three studies",
          1740 + 180 + 643, 2563, 0)

    # S, the single-cycle control, is the arm whose mean most invites a
    # misreading, so both of the numbers the text uses for it are pinned.
    s_wins, s_n = 0, 0
    for r in rows:
        s_n += 1
        if better(float(r["S_mean"]),
                  float(r[r["selected_ordinary_arm"] + "_mean"]),
                  r["metric_direction"]):
            s_wins += 1
    claim("S improves this many of 58 task means", s_wins, 28, 0)
    claim("tasks the win count is out of", s_n, 58, 0)

    # The subgroup split of the three contrasts, counted exactly as
    # scripts/build_m54_tables.py counts them.
    def arm_value(row, arm):
        key = row["selected_ordinary_arm"] if arm == "selF" else arm
        return float(row[key + "_mean"])

    def subgroup_wins(rows, a, b, keep):
        won = total = 0
        for r in rows:
            if not keep(r):
                continue
            total += 1
            x, y = arm_value(r, a), arm_value(r, b)
            if better(x, y, r["metric_direction"]):
                won += 1
        return won, total

    molace = lambda r: r["suite"] == "moleculeace"
    regression = lambda r: r["main_metric"] not in CLASSIFICATION_METRICS
    classification = lambda r: r["main_metric"] in CLASSIFICATION_METRICS
    for a, b, cut, keep, won, total in [
            ("D", "selF", "MoleculeACE", molace, 25, 30),
            ("D", "selF", "regression", regression, 38, 47),
            ("C", "R", "MoleculeACE", molace, 21, 30),
            ("C", "R", "regression", regression, 34, 47),
            ("C", "D", "MoleculeACE", molace, 9, 30),
            ("C", "D", "regression", regression, 17, 47),
            ("C", "D", "classification", classification, 7, 11),
            ("R", "selF", "classification", classification, 7, 11)]:
        got, n = subgroup_wins(rows, a, b, keep)
        claim(f"{a}-{b} wins on the {cut} cut", got, won, 0)
        claim(f"{cut} cut size", n, total, 0)

    # The task-resampling appendix: every interval, count and adjudication
    # it states, against the record the pre-registered script wrote.
    with open(os.path.join(PACKAGE, "data/TASK_VARIATION.json")) as fh:
        tv = json.load(fh)
    claim("resampling draws", tv["resampling"]["B"], 10000, 0)
    claim("resampling seed", tv["resampling"]["seed"], 2601, 0)
    claim("resampled tasks", tv["tasks"], 58, 0)
    claim("resampling repetitions", len(tv["repetitions"]), 5, 0)
    claim("lower percentile", tv["resampling"]["percentiles"][0], 2.5, 0)
    claim("upper percentile", tv["resampling"]["percentiles"][1], 97.5, 0)
    claim("cross-checks against the shipped tables",
          tv["cross_checks"]["checks_run"], 14, 0)
    claim("largest cross-check disagreement, times 1e13",
          1e13 * tv["cross_checks"]["largest_disagreement_with_shipped_records"],
          1.1, 0.05)
    claim("tasks whose selected ordinary arm is F1",
          tv["selected_ordinary_arm_counts"]["F1"], 20, 0)
    claim("tasks whose selected ordinary arm is F3",
          tv["selected_ordinary_arm_counts"]["F3"], 38, 0)
    # The seven intervals the appendix table and prose quote, rounded as
    # printed. "Tasks + repetitions" is the stricter of the two schemes.
    for name, lo, hi in [("D_vs_selected_F", 0.59, 0.83),
                         ("C_vs_selected_F", 0.52, 0.78),
                         ("C_vs_R", 0.52, 0.78),
                         ("C_vs_C0", 0.64, 0.86),
                         ("C_vs_D", 0.28, 0.53),
                         ("D_vs_C", 0.47, 0.72),
                         ("R_vs_selected_F", 0.33, 0.59)]:
        got = tv["contrasts"][name]["two_level_ci"]
        claim(f"{name} two-level interval, lower", got[0], lo, 0.005)
        claim(f"{name} two-level interval, upper", got[1], hi, 0.005)
    cr = tv["contrasts"]["C_vs_R"]
    claim("C-R lower bound, three figures", cr["two_level_ci"][0], 0.517, 0.0005)
    claim("C-R margin above one half, in tasks",
          round(58 * (cr["two_level_ci"][0] - 0.5)), 1, 0)
    # R1 asked for a lower bound above 0.55; on the 1/58 lattice the smallest
    # value clearing that is 32/58, three tasks above the half of 29/58.
    claim("margin the registered prediction asked for, in tasks",
          -(-0.55 * 58 // 1) - 29, 3, 0)
    df = tv["contrasts"]["D_vs_selected_F"]
    claim("D-F observed win fraction", df["win_fraction"], 0.776, 0.0005)
    claim("D-F resampled median", df["two_level_median"], 0.707, 0.0005)
    claim("C-D point estimate",
          tv["contrasts"]["C_vs_D"]["win_fraction"], 0.414, 0.0005)
    claim("D-F3 interval, lower",
          tv["contrasts"]["D_vs_F3"]["two_level_ci"][0], 0.57, 0.005)
    claim("D-F3 interval, upper",
          tv["contrasts"]["D_vs_F3"]["two_level_ci"][1], 0.81, 0.005)
    table = ["D_vs_selected_F", "C_vs_selected_F", "C_vs_R", "C_vs_C0",
             "C_vs_D", "D_vs_C", "R_vs_selected_F"]
    excl = [n for n in table if tv["contrasts"][n]["two_level_excludes_half"]]
    claim("table contrasts excluding one half", len(excl), 4, 0)
    claim("table contrasts straddling one half", len(table) - len(excl), 3, 0)
    wider = tv["two_level_is_wider_than_task_only"]
    claim("contrasts computed in all", len(wider), 10, 0)
    claim("contrasts where two-level is strictly wider",
          sum(wider.values()), 7, 0)
    claim("contrasts where two-level is narrower",
          sum(tv["two_level_is_narrower_than_task_only"].values()), 0, 0)
    claim("win-fraction lattice step", 1 / 58, 0.017, 0.0005)

    # The readout-robustness appendix, against the delivered analysis record.
    with open(os.path.join(PACKAGE, "data/M57_readout_analysis.json")) as fh:
        m57 = json.load(fh)
    claim("M57 arm-seed cells", m57["cells"], 40, 0)
    claim("M57 tasks", m57["tasks"], 58, 0)
    claim("M57 arms", len(m57["arms"]), 8, 0)
    claim("M57 repetitions", len(m57["split_seeds"]), 5, 0)
    claim("M57 linear fits, arms x seeds x tasks",
          len(m57["arms"]) * len(m57["split_seeds"]) * m57["tasks"], 2320, 0)
    claim("M57 indexes no test features",
          m57["test_features_indexed"] is False, True, 0)
    claim("M57 linear arm order",
          m57["arm_order_best_first"]
          == ["C", "D", "S", "F3", "F1", "B", "R", "C0"], True, 0)
    cr, dc = m57["contrasts"]["C_vs_R"], m57["contrasts"]["D_vs_C"]
    cf, df = m57["contrasts"]["C_vs_F3"], m57["contrasts"]["D_vs_F3"]
    claim("M57 C over R, percent", cr["relative_difference_percent"], 0.72, 0.005)
    claim("M57 C over R, seeds", int(cr["seeds_favouring_C"].split("/")[0]), 4, 0)
    claim("M57 C over R, tasks",
          int(cr["tasks_favouring_C_on_the_seed_mean"].split("/")[0]), 35, 0)
    claim("M57 C over R, mean difference", cr["mean_difference"], 0.0030, 0.00005)
    claim("M57 C over R, seed spread",
          cr["seed_spread_of_the_difference"], 0.0032, 0.00005)
    claim("M57 D against C, percent", dc["relative_difference_percent"], -0.08, 0.005)
    claim("M57 D against C, seed spread",
          dc["seed_spread_of_the_difference"], 0.0023, 0.00005)
    claim("M57 D against C, tasks favouring D",
          int(dc["tasks_favouring_D_on_the_seed_mean"].split("/")[0]), 33, 0)
    claim("M57 C over F3, percent", cf["relative_difference_percent"], 0.30, 0.005)
    claim("M57 C over F3, seeds", int(cf["seeds_favouring_C"].split("/")[0]), 3, 0)
    claim("M57 C over F3, tasks",
          int(cf["tasks_favouring_C_on_the_seed_mean"].split("/")[0]), 34, 0)
    claim("M57 D over F3, percent", df["relative_difference_percent"], 0.22, 0.005)
    claim("M57 D over F3, seeds", int(df["seeds_favouring_D"].split("/")[0]), 4, 0)
    claim("M57 D over F3, tasks",
          int(df["tasks_favouring_D_on_the_seed_mean"].split("/")[0]), 31, 0)
    ref = m57["reference_readout_tabpfn"]
    claim("TabPFN validation best arm is F3",
          ref["arm_order_best_first"][0] == "F3", True, 0)
    claim("TabPFN validation, seeds favouring D over F3",
          int(ref["contrasts"]["D_vs_F3"]["seeds_favouring_D"].split("/")[0]), 0, 0)
    claim("contrast signs the two readouts agree on",
          sum(ref["contrast_signs_match_linear"].values()), 1, 0)
    claim("contrasts compared between readouts",
          len(ref["contrast_signs_match_linear"]), 4, 0)

    # The arithmetic-audit paragraph of app:taskresults describes this
    # script and the two verifiers beside it. Those counts went unpinned
    # once, and the paragraph still said five records when a sixth had been
    # added, so they are read off what actually runs.
    import ast
    replays = [n for n in ast.walk(ast.parse(
        open(os.path.join(PACKAGE, "scripts", "replay_records.py")).read()))
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "REPLAYS"]
    claim("archived records replay_records.py re-derives",
          len(replays[0].value.keys), 6, 0)
    record = json.load(open(os.path.join(PACKAGE, "BUILD_VERIFICATION.json")))
    # Against the measured page count, not a literal: the appendix says
    # every page agrees, and a number here would go stale at the next page.
    claim("pages the clean rebuild found identical",
          record["clean_rebuild"]["pages_with_identical_extracted_text"],
          record["pdf_pages"], 0)
    claim("pages the clean rebuild found differing",
          len(record["clean_rebuild"]["pages_whose_text_differs"]), 0, 0)

    # The README makes the paper's headline claims again, to a reader who
    # may never open the PDF, and it is delivered. Its numbers are read out
    # of the file and checked against the same records, so the two cannot
    # drift apart; its page structure is checked in check_package.py.
    readme = open(os.path.join(PACKAGE, "README.md")).read()
    for label, pattern, got in [
            ("README: R improves this many of 58",
             r"R improves\s+(\d+)/58", wins("R", "selF")),
            ("README: C improves this many of 58",
             r"where C improves (\d+)", wins("C", "selF")),
            ("README: lowest share of the teacher gap closed, %",
             r"guidance closes (\d+)--\d+% of that gap",
             min(gap_shares)),
            ("README: highest share of the teacher gap closed, %",
             r"guidance closes \d+--(\d+)% of that gap",
             max(gap_shares))]:
        found = re.search(pattern, readme)
        if not found:
            FAILURES.append(f"{label}: the README no longer states it")
            continue
        claim(label, round(got), int(found.group(1)), 0)

    # Appendix L's table is written by hand rather than generated, so every
    # cell is read back out of it and checked against the record it reports.
    coverage = json.load(open(os.path.join(
        PACKAGE, "data", "M54_READOUT_FEATURE_COVERAGE.json")))
    appx = open(os.path.join(PACKAGE, "sections", "readout_coverage.tex")).read()
    for label, width in (("Adapted encoders", "2048"), ("Frozen teacher T", "512")):
        group = coverage["by_width"][width]
        row = re.search(re.escape(label) + r"\s*&\s*([\d,]+)\s*&\s*(\d+)\s*&\s*"
                        r"(\d+)(?:--(\d+))?\s*of\s*8\s*&\s*(\d+)", appx)
        if not row:
            FAILURES.append(f"appendix L no longer carries a {label!r} row")
            continue
        low, high = int(row.group(3)), int(row.group(4) or row.group(3))
        for what, got, want in (
                ("width", int(row.group(1).replace(",", "")),
                 group["representation_width"]),
                ("columns offered per member", int(row.group(2)),
                 group["features_offered_to_each_member"]),
                ("fewest members reading a feature", low,
                 group["member_appearances_per_feature"][0]),
                ("most members reading a feature", high,
                 group["member_appearances_per_feature"][1]),
                ("fits", int(row.group(5)), group["fits"])):
            claim(f"appendix L, {label}: {what}", want, got, 0)
    for label, pattern, want in (
            ("appendix L: the readout's per-member budget",
             r"per-member budget of\s+(\d+) columns",
             coverage["by_width"]["2048"]["features_offered_to_each_member"]),
            ("appendix L: columns the widest arms export",
             r"every adapted encoder exports ([\d,]+) columns",
             coverage["by_width"]["2048"]["representation_width"]),
            ("appendix L: columns the teacher exports",
             r"frozen\s+teacher T exports ([\d,]+)",
             coverage["by_width"]["512"]["representation_width"]),
            ("appendix L: fits with a recorded selection",
             r"reports all ([\d,]+) fits", coverage["fits_with_recorded_coverage"])):
        found = re.search(pattern, appx)
        if not found:
            FAILURES.append(f"{label}: appendix L no longer states it")
            continue
        claim(label, want, int(found.group(1).replace(",", "")), 0)

    # The guidance-weight sweep: both registered predictions, their
    # adjudication, and every number the appendix uses to say how far the
    # sweep is from settling anything.
    with open(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "tables/m55_derived.json")) as fh:
        m55 = json.load(fh)
    claim("M55 cohort tasks", m55["cohort_tasks"], 42, 0)
    claim("M55 sweep complete", m55["complete"], True, 0)
    claim("M55 reads no test score", m55["test_scores_used"], False, 0)
    claim("M55 P1, R improves on ordinary at some lambda",
          m55["R_improves_on_ordinary_at_some_lambda"], False, 0)
    claim("M55 P2, C outranks R at every shared lambda",
          m55["C_outranks_R_at_every_shared_lambda"], False, 0)
    claim("M55 weights where R beats ordinary adaptation",
          sum(m55["R_beats_ordinary_by_lambda"].values()), 0, 0)
    claim("M55 best lambda for C", m55["best_lambda_by_arm"]["C"], 3.0, 0)
    for lam, want in (("0.1", 23), ("0.3", 20), ("1.0", 26), ("3.0", 27)):
        claim(f"M55 cohort tasks with C below R at lambda {lam}",
              m55["cohort_tasks_where_C_is_below_R_by_lambda"][lam], want, 0)
    for lam, want in (("0.1", 2), ("0.3", 1), ("1.0", 2), ("3.0", 2)):
        claim(f"M55 seeds favouring C at lambda {lam}",
              m55["seeds_favouring_C_by_lambda"][lam], want, 0)
    # How many standard errors the paired mean sits from zero, over three
    # seeds. The appendix leans on these four more than on the means.
    for lam, want in (("0.1", 0.47), ("0.3", 0.16), ("1.0", 1.50), ("3.0", 1.85)):
        per = m55["paired_C_minus_R_per_seed_by_lambda"][lam]
        mean = sum(per) / len(per)
        var = sum((x - mean) ** 2 for x in per) / (len(per) - 1)
        claim(f"M55 mean over standard error at lambda {lam}",
              abs(mean) / (var / len(per)) ** 0.5, want, 0.005)
    claim("M55 the one seed that carries the smallest weight",
          min(m55["paired_C_minus_R_per_seed_by_lambda"]["0.1"]), -0.0050, 0.00005)

    # Last, because it is the count of everything above: the appendix states
    # how many prose numbers this script checks, and the two must agree.
    appendix = open(os.path.join(PACKAGE, "sections",
                                 "results_appendix.tex")).read()
    said = [("the appendix", re.search(r"covers all (\d[\d,]*) of them",
                                       appendix)),
            ("the README", re.search(r"re-derives all (\d[\d,]*) numeric "
                                     r"claims", readme))]
    missing = [where for where, found in said if not found]
    for where in missing:
        FAILURES.append(f"{where} no longer states how many prose numbers "
                        "this script checks")
    total = CHECKS[0] + sum(1 for _, found in said if found)
    for where, found in said:
        if found:
            claim(f"prose numbers this script checks, per {where}", total,
                  int(found.group(1).replace(",", "")), 0)

    print()
    print("not re-derivable from the delivered records, and stated as such "
          "in the appendix:")
    for what, why in sorted(NOT_RE_DERIVABLE.items()):
        print(f"  {what} -- {why}")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} OF {CHECKS[0]} PROSE NUMBERS DISAGREE WITH THE RECORDS")
        for f in FAILURES:
            print("  -", f)
        raise SystemExit(1)
    print(f"ALL {CHECKS[0]} PROSE NUMBERS AGREE WITH THE LOCKED RECORDS")


if __name__ == "__main__":
    main()
