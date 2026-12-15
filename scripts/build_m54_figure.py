#!/usr/bin/env python3
"""Build the main results figure from the locked M54 result files.

Three panels, one per question the controls answer:
  (a) benchmark task wins per arm       -> Q1/Q2, magnitude + identity
  (b) transfer contrasts with intervals -> Q1/Q2, effect + uncertainty (forest)
  (c) transfer error ladder per arm     -> Q3, position on a non-zero scale

Palette: Okabe-Ito subset, validated for CVD separation and print contrast.
Every arm is directly labeled, so identity never rests on color alone.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PACKAGE_RECORDS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "m54")

BLUE = "#0072B2"    # guidance with a real correspondence
VERM = "#D55E00"    # teacher relations replaced or reassigned
GREEN = "#009E73"   # the frozen teacher
GRAY = "#6E6E6E"    # ordinary / frozen-student baselines
INK = "#1A1A1A"
RULE = "#CCCCCC"

CLS = {"pr_auc", "roc_auc", "accuracy", "mcc", "balanced_accuracy",
       "average_precision"}
COLOR = {"C": BLUE, "D": BLUE, "R": VERM, "S": VERM, "B": VERM,
         "T": GREEN, "C0": GRAY, "F1": GRAY, "F3": GRAY}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.2,
    "axes.labelsize": 7.2,
    "axes.titlesize": 7.2,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.dpi": 400,
})


def arm_value(row, arm):
    if arm == "selF":
        return float(row[row["selected_ordinary_arm"] + "_mean"])
    return float(row[arm + "_mean"])


def wins(rows, a, b):
    w = 0
    for r in rows:
        x, y = arm_value(r, a), arm_value(r, b)
        if (x < y) if r["metric_direction"] == "min" else (x > y):
            w += 1
    return w


def panel_wins(ax, rows):
    """Q1/Q2: how many of 58 task means each arm improves over ordinary."""
    arms = ["C0", "F3", "B", "S", "R", "C", "D"]
    labels = {"C0": "C0  frozen", "F3": "F3  ordinary", "B": "B  Morgan",
              "S": "S  random cycle", "R": "R  cycle-matched",
              "C": "C  structure donor", "D": "D  same molecule"}
    vals = [wins(rows, a, "selF") for a in arms]
    y = range(len(arms))
    ax.barh(list(y), vals, height=0.62,
            color=[COLOR[a] for a in arms], linewidth=0)
    # Half of 58 tasks; the 29 tick labels it, so no inline annotation is
    # needed and none can collide with that tick.
    ax.axvline(29, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=3)
    for yi, v in zip(y, vals):
        ax.text(59, yi, str(v), va="center", ha="left", fontsize=6.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels([labels[a] for a in arms])
    ax.set_xlim(0, 64)
    ax.set_xticks([0, 29, 58])
    ax.set_xlabel("Tasks improved, of 58")
    ax.set_title("(a) Correspondence is what helps", loc="left")
    ax.invert_yaxis()
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def panel_forest(ax, tj):
    """Q1/Q2/Q3: paired transfer contrasts with crossed intervals."""
    order = [("C_vs_R", "C  >  R", BLUE), ("C_vs_C0", "C  >  C0", BLUE),
             ("C_vs_F3", "C  >  F3", BLUE), ("D_vs_F3", "D  >  F3", BLUE),
             ("C_vs_D", "C  vs  D", GRAY), ("C_vs_T", "C  <  T", GREEN)]
    comp = tj["analyses"]["primary__raw_nMAE"]["comparisons"]
    ys = list(range(len(order)))
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    for yi, (key, label, col) in zip(ys, order):
        c = comp[key]
        lo, hi = c["crossed_repetition_scaffold_95pct_percentile"]
        g = c["absolute_gain_positive_favors_first_arm"]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.0,
                solid_capstyle="round", zorder=2)
        ax.plot([g], [yi], "o", ms=4.6, color=col, mec="white", mew=0.6,
                zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([o[1] for o in order])
    ax.set_xlabel("nMAE gain, positive favors first")
    ax.set_title("(b) Effects, crossed intervals", loc="left")
    ax.invert_yaxis()
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def panel_ladder(ax, tj):
    """Q3: where each arm sits on the transfer error scale."""
    m = tj["analyses"]["primary__raw_nMAE"]["macro_scores"]
    arms = sorted(m, key=lambda a: -m[a])
    ys = list(range(len(arms)))
    for yi, a in zip(ys, arms):
        ax.plot([m[a]], [yi], "o", ms=4.6, color=COLOR[a], mec="white",
                mew=0.6, zorder=3)
        ax.text(m[a] + 0.0030, yi, f"{m[a]:.4f}", va="center", ha="left",
                fontsize=6.4)
    ax.set_yticks(ys)
    ax.set_yticklabels(arms)
    # A span arrow and its label used to sit above the first row, needing
    # 1.4 rows of headroom to report one number the results paragraph already
    # gives to two decimals.  Dropping both shortens the figure and leaves
    # the row spacing alone; the ladder reads the same without it.
    ax.set_ylim(len(arms) - 0.4, -0.6)
    ax.set_xlim(m["T"] - 0.006, m["R"] + 0.014)
    ax.set_xticks([1.06, 1.09, 1.12])
    ax.set_xlabel("Transfer nMAE, lower is better")
    ax.set_title("(c) The teacher is still ahead", loc="left")
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m54", default=os.environ.get("M54_RUN", PACKAGE_RECORDS),
                    help="M54 records; defaults to data/m54 in this package, "
                         "or to $M54_RUN")
    ap.add_argument("--out", default="figures/guidance_evidence.pdf")
    a = ap.parse_args()
    with open(os.path.join(a.m54, "benchmark",
                           "method_comparison.csv")) as fh:
        rows = list(csv.DictReader(fh))
    with open(os.path.join(a.m54, "transfer",
                           "M54_transfer_results.json")) as fh:
        tj = json.load(fh)

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.48))
    panel_wins(axes[0], rows)
    panel_forest(axes[1], tj)
    panel_ladder(axes[2], tj)
    fig.tight_layout(w_pad=1.5)
    for ext in (".pdf", ".png"):
        p = os.path.splitext(a.out)[0] + ext
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        # No CreationDate: a timestamp would make every rebuild a new
        # digest, and the delivery manifest pins this file.
        fig.savefig(p, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == ".pdf" else None)
        print("wrote", p)


if __name__ == "__main__":
    main()
