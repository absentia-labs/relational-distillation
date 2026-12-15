#!/usr/bin/env python3
"""Build the main-text transfer table from the archived crossed analysis.

Standard library only. This formats existing results; it performs no new
statistical analysis and does not alter the primary estimand or predictions.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "data/m53_crossed/M53_crossed_uncertainty.json"
    results = json.loads(source.read_text())
    assert results["status"] == "PASS" and results["draws"] == 10000
    lines = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
             r"Candidate vs baseline & Gain & Interval\\", r"\midrule"]
    for metric, label in [
        ("raw_nMAE", "Raw nMAE (primary scoring scale)"),
        ("organizer_scale_RAE", "Organizer-scale RAE (post-hoc scoring)"),
    ]:
        block = results["analyses"][metric + "__primary"]["comparisons"]
        lines.append(r"\multicolumn{3}{@{}l}{" + label + r"}\\")
        for key in ("C_vs_F3", "D_vs_F3", "C_vs_D"):
            record = block[key]
            lo, hi = record["intervals"]["crossed_seed_scaffold"]
            gain = record["gain"]
            assert all(math.isfinite(x) for x in (gain, lo, hi)) and lo <= hi
            lines.append(
                f"{key.replace('_vs_', ' vs ')} & ${gain:.5f}$ & "
                f"$[{lo:.5f},{hi:.5f}]$" + r"\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (ROOT / "tables/m53_main_contrasts.tex").write_text("\n".join(lines) + "\n")
    print("Main transfer table rebuilt from the archived post-hoc analysis.")


if __name__ == "__main__":
    main()
