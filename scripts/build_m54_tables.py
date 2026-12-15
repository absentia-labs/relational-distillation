#!/usr/bin/env python3
"""Generate every M54 LaTeX table directly from the locked result JSON/CSV.

No number in the manuscript tables is typed by hand: this script is the only
writer of tables/m54_*.tex.  Run:

    python3 -I scripts/build_m54_tables.py [--m54 <dir>] [--out tables]

The records are delivered with the paper in `data/m54/`, which is the
default; point --m54 at the original run directory to rebuild from there.
"""
import argparse
import csv
import json
import os

PACKAGE_RECORDS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "m54")

CLS_METRICS = {"pr_auc", "roc_auc", "accuracy", "mcc", "balanced_accuracy",
               "average_precision"}

# Display order and labels for encoder conditions.
# Compact labels; the full descriptions live in tab:arms.
ARM_LABEL = {
    "C0": r"C0 \,frozen student",
    "T": r"T \,frozen teacher",
    "F1": r"F1 \,ordinary, low rate",
    "F3": r"F3 \,ordinary",
    "B": r"B \,Morgan targets",
    "S": r"S \,single cycle",
    "R": r"R \,cycle-matched",
    "C": r"C \,structure donor",
    "D": r"D \,same-molecule",
}
BENCH_ORDER = ["C0", "F1", "F3", "B", "S", "R", "C", "D"]
TRANSFER_ORDER = ["C0", "F3", "B", "R", "C", "D", "T"]


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def signed(x, nd=5):
    return f"{x:+.{nd}f}"


def load_bench(m54):
    path = os.path.join(m54, "benchmark", "method_comparison.csv")
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return rows


def is_cls(row):
    return row["main_metric"] in CLS_METRICS


def arm_value(row, arm):
    if arm == "selF":
        return float(row[row["selected_ordinary_arm"] + "_mean"])
    return float(row[arm + "_mean"])


def wins(rows, a, b, subset=None):
    """Count tasks where arm a's five-repetition mean beats arm b's."""
    n = w = 0
    for r in rows:
        if subset is not None and not subset(r):
            continue
        n += 1
        x, y = arm_value(r, a), arm_value(r, b)
        if (x < y) if r["metric_direction"] == "min" else (x > y):
            w += 1
    return w, n


def table_benchmark(rows, bench_json, out):
    """Arm-level benchmark summary: MoleculeACE error plus task-win counts."""
    overall = bench_json["moleculeace_overall_task_average_RMSE"]
    cliff = bench_json["moleculeace_cliff_task_average_RMSE"]
    lines = [
        r"\begin{tabular}{@{}lrrcc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{MoleculeACE RMSE $\downarrow$}"
        r"& \multicolumn{2}{c}{Tasks improved} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Arm & Overall & Cliff & vs.\ F & vs.\ D \\",
        r"\midrule",
    ]
    for arm in BENCH_ORDER:
        wf, nf = wins(rows, arm, "selF")
        wd, nd_ = wins(rows, arm, "D")
        cells = [ARM_LABEL[arm], fmt(overall[arm]), fmt(cliff[arm]),
                 f"{wf}/{nf}", "---" if arm == "D" else f"{wd}/{nd_}"]
        if arm == "D":
            cells = [r"\textbf{" + c + "}" if c != "---" else c for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "m54_benchmark.tex", lines)


def table_benchmark_contrasts(rows, out):
    """Paired benchmark contrasts that answer the three design questions."""
    spec = [
        (r"Guidance helps", "D", "selF"),
        ("", "C", "selF"),
        (r"Correspondence matters", "C", "R"),
        ("", "R", "selF"),
        (r"Reassignment does not", "C", "D"),
        (r"Adaptation helps", "C", "C0"),
    ]
    lines = [
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Question & Contrast & All & MolACE & Reg. & Cls. \\",
        r"\midrule",
    ]
    for label, a, b in spec:
        w, n = wins(rows, a, b)
        wm, nm = wins(rows, a, b, lambda r: r["suite"] == "moleculeace")
        wr, nr = wins(rows, a, b, lambda r: not is_cls(r))
        wc, nc = wins(rows, a, b, is_cls)
        name = f"{a}$-${'F' if b == 'selF' else b}"
        lines.append(" & ".join([label, name, f"{w}/{n}", f"{wm}/{nm}",
                                 f"{wr}/{nr}", f"{wc}/{nc}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "m54_benchmark_contrasts.tex", lines)


def table_transfer(tj, out):
    """Macro transfer scores for all seven arms on both scoring scales."""
    raw = tj["analyses"]["primary__raw_nMAE"]["macro_scores"]
    rae = tj["analyses"]["primary__organizer_scale_RAE"]["macro_scores"]
    sraw = tj["analyses"]["strict_scaffold_diagnostic__raw_nMAE"]["macro_scores"]
    srae = tj["analyses"][
        "strict_scaffold_diagnostic__organizer_scale_RAE"]["macro_scores"]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Primary (2{,}282)}"
        r"& \multicolumn{2}{c}{Scaffold (1{,}649)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Arm & nMAE & RAE & nMAE & RAE \\",
        r"\midrule",
    ]
    for arm in TRANSFER_ORDER:
        cells = [ARM_LABEL[arm], fmt(raw[arm], 5), fmt(rae[arm], 5),
                 fmt(sraw[arm], 5), fmt(srae[arm], 5)]
        if arm == "T":
            lines.append(r"\midrule")
            cells = [r"\textbf{" + c + "}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "m54_transfer.tex", lines)


def table_transfer_contrasts(tj, out):
    """Primary-cohort transfer contrasts with crossed percentile intervals."""
    order = [("C_vs_R", r"C$-$R"), ("C_vs_C0", r"C$-$C0"),
             ("C_vs_F3", r"C$-$F3"), ("D_vs_F3", r"D$-$F3"),
             ("C_vs_D", r"C$-$D"), ("C_vs_T", r"C$-$T")]
    raw = tj["analyses"]["primary__raw_nMAE"]["comparisons"]
    rae = tj["analyses"]["primary__organizer_scale_RAE"]["comparisons"]
    lines = [
        r"\begin{tabular}{@{}lrcrc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Raw nMAE}"
        r"& \multicolumn{2}{c}{Organizer RAE} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Contrast & Gain & 95\% crossed & Gain & 95\% crossed \\",
        r"\midrule",
    ]
    for key, label in order:
        row = [label]
        for src in (raw, rae):
            c = src[key]
            lo, hi = c["crossed_repetition_scaffold_95pct_percentile"]
            excl = (lo > 0) or (hi < 0)
            ci = f"[{signed(lo)},\\,{signed(hi)}]"
            if excl:
                ci = r"\textbf{" + ci + "}"
            row += [signed(c["absolute_gain_positive_favors_first_arm"]), ci]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "m54_transfer_contrasts.tex", lines)


def table_crossed_full(tj, out):
    """Appendix: every contrast on both cohorts and both scoring scales.

    Replaces the M53-era table.  M54 re-ran the bootstrap over the expanded
    arm set with common draws, so all intervals in the paper now come from
    one resampling; point estimates are unchanged from M53.  M54 records
    scaffold-only and crossed intervals, not the earlier repetition-only
    column, which is therefore dropped.
    """
    pops = [("primary__raw_nMAE", "Primary / raw nMAE"),
            ("strict_scaffold_diagnostic__raw_nMAE", "Strict / raw nMAE"),
            ("primary__organizer_scale_RAE", "Primary / organizer RAE"),
            ("strict_scaffold_diagnostic__organizer_scale_RAE",
             "Strict / organizer RAE")]
    order = [("C_vs_R", r"C vs R"), ("C_vs_C0", r"C vs C0"),
             ("C_vs_T", r"C vs T"), ("C_vs_F3", r"C vs F3"),
             ("D_vs_F3", r"D vs F3"), ("C_vs_D", r"C vs D")]
    lines = [
        r"\begin{tabular}{@{}llrcc@{}}",
        r"\toprule",
        r"Population / scale & Contrast & Gain & Scaffold only"
        r" & Crossed \\",
        r"\midrule",
    ]
    for pi, (key, plabel) in enumerate(pops):
        if pi:
            lines.append(r"\midrule")
        comps = tj["analyses"][key]["comparisons"]
        for ci, (ckey, clabel) in enumerate(order):
            c = comps[ckey]
            so = c["scaffold_only_95pct_percentile"]
            cr = c["crossed_repetition_scaffold_95pct_percentile"]
            lines.append(" & ".join([
                plabel if ci == 0 else "",
                clabel,
                signed(c["absolute_gain_positive_favors_first_arm"]),
                f"[{signed(so[0])},\\,{signed(so[1])}]",
                f"[{signed(cr[0])},\\,{signed(cr[1])}]",
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "m54_crossed_full.tex", lines)


def derived_quantities(tj, rows, bj, out):
    """Quantities quoted in the prose, recomputed here so they stay auditable.

    The teacher-gap fraction asks how much of the distance between ordinary
    adaptation and the teacher used directly a guided arm actually closes.
    """
    res = {}
    # MoleculeACE task-averaged RMSE of the validation-selected ordinary arm,
    # which is the primary benchmark comparator.
    mace = [r for r in rows if r["suite"] == "moleculeace"]
    sel = sum(arm_value(r, "selF") for r in mace) / len(mace)
    overall = bj["moleculeace_overall_task_average_RMSE"]
    cliff = bj["moleculeace_cliff_task_average_RMSE"]
    res["benchmark_moleculeace"] = {
        "n_tasks": len(mace),
        "selected_ordinary_overall_RMSE": sel,
        "overall_RMSE": overall,
        "cliff_RMSE": cliff,
        "relative_reduction_vs_selected_percent": {
            a: 100 * (sel - overall[a]) / sel for a in BENCH_ORDER
        },
        "cliff_relative_reduction_vs_F3_percent": {
            a: 100 * (cliff["F3"] - cliff[a]) / cliff["F3"] for a in BENCH_ORDER
        },
    }
    for scale, key in (("raw_nMAE", "primary__raw_nMAE"),
                       ("organizer_RAE", "primary__organizer_scale_RAE")):
        m = tj["analyses"][key]["macro_scores"]
        gap = m["F3"] - m["T"]
        res[scale] = {
            "macro": {a: m[a] for a in TRANSFER_ORDER},
            "ordinary_to_teacher_gap": gap,
            "teacher_gap_closed_fraction": {
                a: (m["F3"] - m[a]) / gap for a in ("C", "D", "C0", "R")
            },
        }
    path = os.path.join(out, "m54_derived.json")
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote", path)
    for scale in ("raw_nMAE", "organizer_RAE"):
        v = res[scale]
        frac = v["teacher_gap_closed_fraction"]
        print(f"  {scale}: gap={v['ordinary_to_teacher_gap']:.5f} "
              + " ".join(f"{a}={100 * frac[a]:.1f}%" for a in ("C", "D")))


def write(out, name, lines):
    path = os.path.join(out, name)
    with open(path, "w") as fh:
        fh.write("% Generated by scripts/build_m54_tables.py -- do not edit.\n")
        fh.write("\n".join(lines) + "\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m54", default=os.environ.get("M54_RUN", PACKAGE_RECORDS),
                    help="M54 records; defaults to data/m54 in this package, "
                         "or to $M54_RUN")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    rows = load_bench(a.m54)
    with open(os.path.join(a.m54, "benchmark",
                           "M54_benchmark_results.json")) as fh:
        bj = json.load(fh)
    with open(os.path.join(a.m54, "transfer",
                           "M54_transfer_results.json")) as fh:
        tj = json.load(fh)
    os.makedirs(a.out, exist_ok=True)
    table_benchmark(rows, bj, a.out)
    table_benchmark_contrasts(rows, a.out)
    table_transfer(tj, a.out)
    table_transfer_contrasts(tj, a.out)
    table_crossed_full(tj, a.out)
    derived_quantities(tj, rows, bj, a.out)


if __name__ == "__main__":
    main()
