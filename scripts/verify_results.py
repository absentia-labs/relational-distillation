"""Recompute manuscript arithmetic from the included compact result tables.

This check verifies tabulation and aggregation. It does not refit models,
recompute official evaluator outputs from raw targets, rerun the scaffold
bootstrap, or independently establish the training-data boundaries.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("C0", "F1", "F3", "C", "S", "B")
SEEDS = (42, 117, 709, 1701, 9001)
TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context):
    require(math.isfinite(actual), f"Nonfinite result for {context}")
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            f"Mismatch for {context}: {actual} versus {expected}")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def counts(values):
    return {
        "wins": sum(value > TOLERANCE for value in values),
        "losses": sum(value < -TOLERANCE for value in values),
        "ties": sum(abs(value) <= TOLERANCE for value in values),
    }


def verify_m52(data, summary):
    score_rows = read_csv(data / "official_scores.csv")
    task_rows = read_csv(data / "method_comparison.csv")
    task_map = {row["task"]: row for row in task_rows}
    require(len(task_rows) == len(task_map) == 58, "Expected 58 unique M52 tasks")
    require(len(score_rows) == 58 * 5 * 6, "Expected 1,740 M52 score records")
    scores = defaultdict(list)
    lookup = {}
    for row in score_rows:
        task, seed, arm = row["task"], int(row["split_seed"]), row["arm"]
        key = (task, seed, arm)
        require(key not in lookup, f"Duplicate M52 score {key}")
        require(task in task_map and seed in SEEDS and arm in ARMS,
                f"Unexpected M52 score key {key}")
        require(row["metric_direction"] == task_map[task]["metric_direction"]
                and row["main_metric"] == task_map[task]["main_metric"],
                f"Metric definition differs for {task}")
        score = float(row["score"])
        require(math.isfinite(score), f"Nonfinite M52 score {key}")
        scores[(task, arm)].append(score)
        lookup[key] = row
    for task, metadata in task_map.items():
        for arm in ARMS:
            values = scores[(task, arm)]
            require(len(values) == 5, f"Missing paired repetition for {task}/{arm}")
            close(mean(values), float(metadata[arm + "_mean"]), f"{task}/{arm} mean")
            close(stdev(values), float(metadata[arm + "_sample_sd"]), f"{task}/{arm} SD")

    comparisons = {}
    for comparator in ("F3", "selected_F", "C0", "S", "B"):
        gains = []
        for task, row in task_map.items():
            arm = row["selected_ordinary_arm"] if comparator == "selected_F" else comparator
            require(arm in ARMS, f"Invalid ordinary-arm selection for {task}")
            sign = 1 if row["metric_direction"] == "max" else -1
            gains.append(sign * (mean(scores[(task, "C")]) - mean(scores[(task, arm)])))
        comparisons[comparator] = counts(gains)
        expected = summary["descriptive_task_mean_comparisons"][comparator]
        require(all(comparisons[comparator][key] == value for key, value in expected.items()),
                f"M52 task comparison differs for {comparator}")

    ace_tasks = sorted(task for task in task_map if task.startswith("CHEMBL"))
    require(len(ace_tasks) == 30, "Expected 30 MoleculeACE tasks")
    ace_means = {}
    for metric in ("score", "cliff_rmse"):
        stored = summary["moleculeace_descriptive_means"][metric]
        means = {}
        for method in (*ARMS, "selected_F"):
            values = []
            for task in ace_tasks:
                arm = task_map[task]["selected_ordinary_arm"] if method == "selected_F" else method
                values.extend(float(lookup[(task, seed, arm)][metric]) for seed in SEEDS)
            means[method] = mean(values)
            close(means[method], stored[method], f"MoleculeACE {metric}/{method}")
        ace_means[metric] = means
        for comparator in ("F3", "selected_F", "C0", "S", "B"):
            relative = 100 * (1 - means["C"] / means[comparator])
            close(relative, stored["C_vs_" + comparator]["relative_reduction_percent"],
                  f"MoleculeACE {metric} reduction versus {comparator}")

    selected = Counter(row["selected_ordinary_arm"] for row in task_rows)
    require(dict(selected) == summary["selected_baseline_counts"], "Ordinary-arm selection counts differ")
    return {"score_records": len(score_rows), "tasks": len(task_map),
            "C_task_comparisons": comparisons, "MoleculeACE_means": ace_means}


def verify_m53(data, summary):
    rows = read_csv(data / "M53_endpoint_results.csv")
    results = json.loads((data / "M53_results.json").read_text())
    require(len(rows) == len({row["endpoint"] for row in rows}) == 9,
            "Expected nine unique M53 endpoints")
    require(results == summary["prespecified_results"], "M53 stored result copies differ")
    means = {}
    for arm in ("C", "F3", "D", "B"):
        values = []
        for row in rows:
            scale = float(row["context_scale"])
            require(scale > 0, f"Nonpositive scale for {row['endpoint']}")
            values.append(float(row[arm + "_MAE"]) / scale)
        means[arm] = mean(values)
    primary = results["primary"]["comparisons_C_vs"]
    endpoint_changes = {}
    for comparator, record in primary.items():
        close(means["C"], record["C_macro_normalized_mae"], "M53 C normalized MAE")
        close(means[comparator], record["baseline_macro_normalized_mae"],
              f"M53 {comparator} normalized MAE")
        gain = means[comparator] - means["C"]
        close(gain, record["absolute_gain_positive_favors_C"], f"M53 gain versus {comparator}")
        close(100 * (1 - means["C"] / means[comparator]), record["relative_gain_percent"],
              f"M53 relative gain versus {comparator}")
        close(mean(record["seedwise_gains"]), gain, f"M53 paired-seed mean versus {comparator}")
        gains = [(float(row[comparator + "_MAE"]) - float(row["C_MAE"])) /
                 float(row["context_scale"]) for row in rows]
        observed_counts = counts(gains)
        require(all(observed_counts[key] == record[key] for key in ("wins", "losses", "ties")),
                f"M53 endpoint comparison differs for {comparator}")
        endpoint_changes[comparator] = {
            row["endpoint"]: 100 * (1 - float(row["C_MAE"]) / float(row[comparator + "_MAE"]))
            for row in rows
        }
    # The compact data contain the diagnostic aggregate report, not its raw
    # endpoint errors. Check those reported arithmetic identities only.
    diagnostic = results["strict_scaffold_diagnostic"]["comparisons_C_vs"]
    for comparator, record in diagnostic.items():
        baseline, guided = record["baseline_macro_normalized_mae"], record["C_macro_normalized_mae"]
        close(baseline - guided, record["absolute_gain_positive_favors_C"],
              f"M53 scaffold diagnostic gain versus {comparator}")
        close(100 * (1 - guided / baseline), record["relative_gain_percent"],
              f"M53 scaffold diagnostic relative gain versus {comparator}")
        close(mean(record["seedwise_gains"]), baseline - guided,
              f"M53 scaffold diagnostic paired-seed mean versus {comparator}")
    return {"endpoints": len(rows), "macro_normalized_MAE": means,
            "C_endpoint_reduction_percent": endpoint_changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    summary = json.loads((args.data_dir / "verified_numeric_summary.json").read_text())
    result = {
        "status": "COMPACT_RESULT_ARITHMETIC_VERIFIED",
        "m52": verify_m52(args.data_dir, summary["m52"]),
        "m53": verify_m53(args.data_dir, summary["m53"]),
        "scope": "Saved score aggregation and reported arithmetic. Full training, raw-target evaluator replay, bootstrap replay, and molecular boundary audits require the original run artifacts.",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
