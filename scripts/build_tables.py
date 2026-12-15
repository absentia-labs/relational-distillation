"""Regenerate appendix tables from the compact manuscript evidence."""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_table(path, lines):
    path.write_text("\n".join(lines) + "\n")


def boundaries(summary, output):
    rows = summary["m52"]["donor_assignment_diagnostics"]
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"Paired split seed & Unique fit states & Fit measurements & C donor Tanimoto & S donor Tanimoto \\",
             r"\midrule"]
    for row in rows:
        values = [str(row["seed"]), f'{row["unique_fit_states"]:,}', f'{row["fit_measurements"]:,}',
                  f'{row["C_mean_Tanimoto"]:.4f}', f'{row["S_mean_Tanimoto"]:.4f}']
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(output / "m52_boundaries_and_donors.tex", lines)


def m52_tasks(data, output):
    metric_names = {
        "overall_test_rmse": r"RMSE $\downarrow$", "mean_squared_error": r"MSE $\downarrow$",
        "mean_absolute_error": r"MAE $\downarrow$", "roc_auc": r"ROC-AUC $\uparrow$",
        "pr_auc": r"PR-AUC $\uparrow$", "pearsonr": r"$r\uparrow$", "spearmanr": r"$\rho\uparrow$",
    }
    lines = [r"\begingroup", r"\setlength{\tabcolsep}{1.2pt}",
             r"\renewcommand{\arraystretch}{1.25}", r"\footnotesize",
             r"\begin{longtable}{p{1.20in}lrrrrrr}",
             r"\caption{All 58 M52 tasks. Each cell reports mean $\pm$ sample SD across the five paired repetitions. F is the validation-selected F1/F3 baseline. Lower RMSE, MSE and MAE and higher AUC and correlations are better. Task populations overlap.}\label{tab:m52-all}\\",
             r"\toprule", r"Task & Metric & Frozen & F & F3 & C & S & B \\",
             r"\midrule", r"\endfirsthead",
             r"\multicolumn{8}{l}{\textit{Table~\ref{tab:m52-all} continued}}\\",
             r"\toprule", r"Task & Metric & Frozen & F & F3 & C & S & B \\",
             r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for row_index, row in enumerate(read_csv(data / "method_comparison.csv")):
        if row_index == 28:
            lines.append(r"\newpage")
        name = row["task"].replace("polaris/", "").replace("tdcommons/", "")
        name = name.replace("_", r"\_").replace("-", r"-\allowbreak ")
        metric = metric_names[row["main_metric"]]
        cells = []
        for arm in ("C0", row["selected_ordinary_arm"], "F3", "C", "S", "B"):
            value, spread = float(row[arm + "_mean"]), float(row[arm + "_sample_sd"])
            precision = ".2f" if abs(value) >= 10 else ".3f"
            cells.append("$" + format(value, precision) + r"\,{\scriptstyle\pm}\," + format(spread, precision) + "$")
        lines.append(name + " & " + metric + " & " + " & ".join(cells) + r" \\")
    lines += [r"\end{longtable}", r"\endgroup"]
    write_table(output / "m52_all_tasks_longtable.tex", lines)


def m53_endpoints(data, output):
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Endpoint & Test labels & F3 & C & D & B & C gain vs F3 (\%) \\", r"\midrule"]
    for row in read_csv(data / "M53_endpoint_results.csv"):
        name = row["endpoint"].replace("Permeability ", "").replace("A>B", r"A$>$B")
        gain = 100 * (1 - float(row["C_MAE"]) / float(row["F3_MAE"]))
        cells = [row["observed_test_rows"], *(f'{float(row[arm + "_MAE"]):.3f}' for arm in ("F3", "C", "D", "B")), f"{gain:+.2f}"]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(output / "m53_endpoints_tabular.tex", lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.data_dir / "verified_numeric_summary.json").read_text())
    boundaries(summary, args.output_dir)
    m52_tasks(args.data_dir, args.output_dir)
    m53_endpoints(args.data_dir, args.output_dir)
    print(f"Wrote three appendix tables to {args.output_dir}")


if __name__ == "__main__":
    main()
