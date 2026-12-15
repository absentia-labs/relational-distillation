"""Regenerate the two result figures from the included compact tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TEAL, GREY, PURPLE, DARK, ORANGE = "#087F8C", "#D9DEE2", "#7B4FA3", "#263238", "#C77724"


def overview(data, output):
    summary = json.loads((data / "verified_numeric_summary.json").read_text())
    with (data / "M53_endpoint_results.csv").open(newline="") as stream:
        endpoints = list(csv.DictReader(stream))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.75, 3.55), gridspec_kw={"width_ratios": [1, 1.55]})
    labels = ["Same-rate FT", "Selected-rate FT", "Frozen encoder", "Random donors", "Morgan guidance"]
    controls = ["F3", "selected_F", "C0", "S", "B"]
    wins = np.array([summary["m52"]["descriptive_task_mean_comparisons"][c]["wins"] for c in controls])
    positions = np.arange(len(wins))
    left.barh(positions, wins, color=TEAL, height=.58)
    left.barh(positions, 58 - wins, left=wins, color=GREY, height=.58)
    for position, value in enumerate(wins):
        left.text(value / 2, position, str(value), ha="center", va="center",
                  color="white", fontweight="bold", fontsize=8)
    left.set_yticks(positions, labels)
    left.invert_yaxis()
    left.set_xlim(0, 58)
    left.set_xticks([0, 29, 58])
    left.axvline(29, color="white", lw=.7)
    left.set_xlabel("Tasks improved / 58")
    left.set_title("(a) M52  ·  matched TabPFN", loc="left", fontweight="bold")
    left.tick_params(axis="y", length=0)
    left.spines["left"].set_visible(False)

    endpoint_labels = ["LogD", "KSOL", "HLM CLint", "MLM CLint", "Caco-2 Papp",
                       "Caco-2 efflux", "MPPB", "MBPB", "MGMB"]
    positions = np.arange(len(endpoints))
    for comparator, offset, color, label in [
        ("F3", -.16, TEAL, "C vs ordinary FT"),
        ("D", .16, PURPLE, "C vs same-molecule guidance"),
    ]:
        gains = [100 * (1 - float(row["C_MAE"]) / float(row[comparator + "_MAE"])) for row in endpoints]
        right.barh(positions + offset, gains, height=.28, color=color, label=label)
    right.set_yticks(positions, endpoint_labels)
    right.invert_yaxis()
    right.axvline(0, color=DARK, lw=.7)
    right.set_xlim(-7, 8)
    right.set_xticks([-6, -3, 0, 3, 6])
    right.set_xlabel("MAE reduction with C (%)")
    right.set_title("(b) M53  ·  transfer endpoints", loc="left", fontweight="bold")
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.14), frameon=False)
    fig.subplots_adjust(left=.16, right=.98, top=.9, bottom=.23, wspace=.63)
    save(fig, output / "results_overview")


def uncertainty(data, output):
    results = json.loads((data / "M53_results.json").read_text())
    comparisons = results["primary"]["comparisons_C_vs"]
    seeds = [42, 117, 709, 1701, 9001]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.75, 2.65), gridspec_kw={"width_ratios": [1.15, 1]})
    for comparator, color, label in [
        ("F3", TEAL, "Ordinary FT"),
        ("D", PURPLE, "Same-molecule guidance"),
        ("B", ORANGE, "Morgan guidance"),
    ]:
        left.plot(np.arange(5), comparisons[comparator]["seedwise_gains"], "o-",
                  color=color, markersize=4, lw=1, label=label)
    left.axhline(0, color=DARK, lw=.7)
    left.set_xticks(np.arange(5), [str(seed) for seed in seeds])
    left.set_xlabel("Paired split seed")
    left.set_ylabel("Normalized MAE gain with C")
    left.set_title("(a) Paired models on full test split", loc="left", fontweight="bold")
    left.legend(frameon=False, fontsize=6.7, loc="upper right")
    for position, (comparator, color) in enumerate([("F3", TEAL), ("D", PURPLE), ("B", ORANGE)]):
        record = comparisons[comparator]
        gain = record["absolute_gain_positive_favors_C"]
        lower, upper = record["paired_scaffold_bootstrap"]["95pct_percentile"]
        right.errorbar(gain, position, xerr=[[gain - lower], [upper - gain]], fmt="o",
                       color=color, markersize=5, capsize=3, lw=1.2)
    right.axvline(0, color=DARK, lw=.7)
    right.set_yticks([0, 1, 2], ["Ordinary FT", "Same molecule", "Morgan"])
    right.invert_yaxis()
    right.set_xlabel("Mean gain and 95% scaffold interval")
    right.set_title("(b) Conditional on fitted seeds", loc="left", fontweight="bold")
    right.set_xlim(-.008, .029)
    fig.subplots_adjust(left=.09, right=.99, top=.85, bottom=.22, wspace=.61)
    save(fig, output / "transfer_uncertainty")


def save(figure, stem):
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight",
                   pad_inches=.03, metadata={"CreationDate": None})
    figure.savefig(stem.with_suffix(".png"), dpi=190, bbox_inches="tight", pad_inches=.03)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    overview(args.data_dir, args.output_dir)
    uncertainty(args.data_dir, args.output_dir)
    print(f"Wrote both result figures to {args.output_dir}")


if __name__ == "__main__":
    main()
