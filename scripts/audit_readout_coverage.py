#!/usr/bin/env python3
"""How much of each representation does one readout ensemble member see?

Every arm in the paper is scored by the same eight-member TabPFN recipe, whose
preprocessor offers at most ``max_features_per_estimator`` columns to any one
member.  The executed preset sets that budget to 768.  A 512-dimensional
teacher representation fits inside it, so every member reads all of it; a
2,048-dimensional student representation does not, so the members read
disjointly-sampled thirds and the ensemble covers the width between them.
That asymmetry is a property of the fixed readout, not of the representations,
and it bears on the frozen-teacher comparison of Q3.

The executed backend recorded the realized selection for every fit.  With
``--m54`` pointed at the original run directory this script re-derives the
delivered summary from those receipts; with no arguments it checks that the
delivered summary is arithmetically consistent, which is what a reader without
the run directories can do.
"""
import argparse
import glob
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DELIVERED = ROOT / "data" / "M54_READOUT_FEATURE_COVERAGE.json"
MEMBERS = 8


def coverage_of(receipt):
    """Depth-first search for the recorded coverage block."""
    if isinstance(receipt, dict):
        if "feature_coverage" in receipt:
            return receipt["feature_coverage"]
        for value in receipt.values():
            found = coverage_of(value)
            if found is not None:
                return found
    return None


def measure(run_dir):
    groups, scanned, without = Counter(), 0, 0
    for pattern in ("transfer/predictions/*/*/receipt.json",
                    "benchmark/predictions/*/*/receipt.json"):
        for path in glob.glob(os.path.join(run_dir, pattern), recursive=True):
            scanned += 1
            try:
                block = coverage_of(json.loads(Path(path).read_text()))
            except (ValueError, OSError):
                block = None
            if block is None:
                raise SystemExit("a prediction receipt records no feature coverage: " + path)
            if block.get("constant_target_path"):
                without += 1
                continue
            offered = {m["input_features_offered"] for m in block["members"]}
            if len(offered) != 1:
                raise SystemExit("members of one fit were offered different widths: " + path)
            if len(block["members"]) != MEMBERS:
                raise SystemExit("a fit did not record %d members: %s" % (MEMBERS, path))
            if block["features_offered_to_members"] != block["input_width"]:
                raise SystemExit("a fit left part of its input uncovered: " + path)
            groups[(block["input_width"], offered.pop(),
                    block["minimum_member_appearances"],
                    block["maximum_member_appearances"])] += 1
    return groups, scanned, without


def summarize(groups, scanned, without):
    widths = {}
    for (width, offered, low, high), fits in sorted(groups.items()):
        key = str(width)
        if key in widths:
            raise SystemExit("width %d behaved in more than one way across fits" % width)
        widths[key] = {"representation_width": width,
                       "features_offered_to_each_member": offered,
                       "member_appearances_per_feature": [low, high],
                       "fits": fits,
                       "whole_representation_per_member": offered == width}
    return {"readout": "one eight-member TabPFN v3.5 predictor, seed 2601, balanced "
                       "feature subsampling, per-member budget 768",
            "members": MEMBERS,
            "by_width": widths,
            "fits_with_recorded_coverage": sum(groups.values()),
            "prediction_receipts_scanned": scanned,
            "fits_on_the_constant_target_path": without,
            "scope": "Columns offered to each ensemble member, read back from the "
                     "executed fits. It does not say a column influenced a prediction: "
                     "a constant or transformed column need not. M53's receipts predate "
                     "the recorder and are not counted."}


def check(record):
    """What a reader without the run directories can still verify."""
    bad = []
    budget = 768
    for key, g in record["by_width"].items():
        width, offered = g["representation_width"], g["features_offered_to_each_member"]
        low, high = g["member_appearances_per_feature"]
        if int(key) != width:
            bad.append(f"width {key} is filed under {width}")
        if offered != min(width, budget):
            bad.append(f"width {width}: members were offered {offered}, not min(width, {budget})")
        if offered * MEMBERS < width:
            bad.append(f"width {width}: {MEMBERS} members of {offered} cannot cover it")
        if g["whole_representation_per_member"] != (offered == width):
            bad.append(f"width {width}: the whole-representation flag disagrees with the counts")
        if offered == width:
            if (low, high) != (MEMBERS, MEMBERS):
                bad.append(f"width {width}: members see everything, so every feature "
                           f"should appear {MEMBERS} times, not {low}-{high}")
        else:
            mean = offered * MEMBERS / width
            if not low >= 1:
                bad.append(f"width {width}: a feature reached no member")
            if not high <= MEMBERS:
                bad.append(f"width {width}: a feature reached more members than exist")
            if not low <= mean <= high:
                bad.append(f"width {width}: mean appearances {mean:.3f} is outside "
                           f"the recorded range {low}-{high}")
    total = sum(g["fits"] for g in record["by_width"].values())
    if total != record["fits_with_recorded_coverage"]:
        bad.append(f"the per-width fits sum to {total}, the record says "
                   f"{record['fits_with_recorded_coverage']}")
    if record["fits_with_recorded_coverage"] + record["fits_on_the_constant_target_path"] \
            != record["prediction_receipts_scanned"]:
        bad.append("the fit counts do not add up")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--m54", type=Path, help="the original M54 run directory")
    p.add_argument("--output", type=Path, default=DELIVERED)
    a = p.parse_args()

    if a.m54:
        record = summarize(*measure(str(a.m54)))
        bad = check(record)
        if bad:
            raise SystemExit("re-derived record fails its own checks:\n  " + "\n  ".join(bad))
        if a.output == DELIVERED and DELIVERED.is_file():
            old = json.loads(DELIVERED.read_text())
            if old != record:
                raise SystemExit("the re-derived coverage differs from the delivered record")
            print(json.dumps({"status": "PASS", "re_derived_from": str(a.m54),
                              "agrees_with_delivered": True}, indent=2))
            return
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(json.dumps(record, indent=2, sort_keys=True))
        return

    if not DELIVERED.is_file():
        raise SystemExit("no delivered coverage record; run with --m54 to build one")
    record = json.loads(DELIVERED.read_text())
    bad = check(record)
    if bad:
        print(json.dumps({"status": "FAIL", "failures": bad}, indent=2))
        raise SystemExit(1)
    print(json.dumps({"status": "PASS",
                      "widths_checked": sorted(record["by_width"]),
                      "fits_with_recorded_coverage": record["fits_with_recorded_coverage"],
                      "scope": "arithmetic of the delivered record; the receipts it "
                               "summarizes are not delivered"}, indent=2))


if __name__ == "__main__":
    main()
