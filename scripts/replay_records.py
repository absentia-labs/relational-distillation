#!/usr/bin/env python3
"""Re-derive each archived evidence record and compare, instead of overwriting.

The records under `data/` are pinned by `MANIFEST_SHA256.json`, so a verifier
that rewrote one in place would break the delivered digests -- and it would,
because every re-derivation lands a few last bits away on different library
versions. The error magnitudes these records report are all meant to be zero,
so the bits are noise, but a digest cannot tell noise from a changed result.

So each verifier now writes to `work/` and this script does the comparing:
non-numeric fields must match exactly, a near-zero number must stay near zero,
and any other number must agree to a relative tolerance. It reports the
largest disagreement it saw, which is the number worth reading.

    python3 -I scripts/replay_records.py [--only NAME ...] [--list]

Needs NumPy. The crossed-uncertainty and sensitivity replays resample and take
a few minutes; the rest are seconds.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"

# Values that should be zero: compare absolutely, not relatively.
NEAR_ZERO = 1e-6
RELATIVE = 1e-9

REPLAYS = {
    "random_cycle": {
        "run": ["scripts/verify_random_cycle.py", "--output", str(WORK)],
        "compare": [("RANDOM_CYCLE_VERIFICATION.json",
                     "data/RANDOM_CYCLE_VERIFICATION.json")],
    },
    "donor_cycles": {
        "run": ["scripts/audit_m52_donor_cycles.py", "--output", str(WORK)],
        "compare": [("M52_DONOR_CYCLE_AUDIT.json",
                     "data/M52_DONOR_CYCLE_AUDIT.json")],
    },
    "theory": {
        "run": ["scripts/verify_theory.py", "--no-plot",
                "--output", str(WORK / "THEORY_VERIFICATION.json")],
        "compare": [("THEORY_VERIFICATION.json", "data/THEORY_VERIFICATION.json")],
    },
    "crossed": {
        "run": ["scripts/analyze_m53_crossed_uncertainty.py",
                "--output", str(WORK / "m53_crossed")],
        "compare": [("m53_crossed/M53_crossed_uncertainty.json",
                     "data/m53_crossed/M53_crossed_uncertainty.json"),
                    ("m53_crossed/M53_crossed_draws.npz",
                     "data/m53_crossed/M53_crossed_draws.npz")],
        "slow": True,
    },
    "task_variation": {
        "run": ["scripts/bootstrap_task_variation.py",
                "--out", str(WORK / "TASK_VARIATION.json")],
        "compare": [("TASK_VARIATION.json", "data/TASK_VARIATION.json")],
    },
    "sensitivity": {
        "run": ["scripts/recompute_m53_sensitivity.py",
                "--output", str(WORK / "m53_sensitivity")],
        "compare": [("m53_sensitivity/M53_metric_sensitivity.json",
                     "data/m53_sensitivity/M53_metric_sensitivity.json")],
        "slow": True,
    },
}

# Fields that legitimately differ between a replay and the archive.
IGNORED_KEYS = {"npz_sha256", "draws_sha256", "generated", "timestamp",
                "elapsed_seconds", "output_directory", "command"}


class Diff:
    def __init__(self):
        self.hard = []        # a changed result
        self.worst = 0.0      # largest numeric disagreement seen
        self.worst_at = ""
        self.numbers = 0

    def number(self, path, got, want):
        self.numbers += 1
        if got == want:
            return
        if abs(want) < NEAR_ZERO and abs(got) < NEAR_ZERO:
            scale = abs(got - want)            # both ~0: absolute
        else:
            scale = abs(got - want) / max(abs(want), NEAR_ZERO)
            if scale > RELATIVE:
                self.hard.append(f"{path}: {got!r} vs archived {want!r}")
        if scale > self.worst:
            self.worst, self.worst_at = scale, path


def compare(got, want, d, path=""):
    if isinstance(want, dict) and isinstance(got, dict):
        for key in sorted(set(want) | set(got)):
            if key in IGNORED_KEYS:
                continue
            if key not in want or key not in got:
                d.hard.append(f"{path}/{key}: only in "
                              f"{'replay' if key in got else 'archive'}")
                continue
            compare(got[key], want[key], d, f"{path}/{key}")
    elif isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            d.hard.append(f"{path}: {len(got)} entries vs archived {len(want)}")
            return
        for i, (g, w) in enumerate(zip(got, want)):
            compare(g, w, d, f"{path}[{i}]")
    elif isinstance(want, bool) or isinstance(got, bool):
        if got is not want:
            d.hard.append(f"{path}: {got!r} vs archived {want!r}")
    elif isinstance(want, (int, float)) and isinstance(got, (int, float)):
        d.number(path, float(got), float(want))
    elif got != want:
        d.hard.append(f"{path}: {got!r} vs archived {want!r}")


def compare_npz(got_path, want_path, d):
    import numpy as np
    got, want = np.load(got_path), np.load(want_path)
    if sorted(got.files) != sorted(want.files):
        d.hard.append("npz: array names differ")
        return
    for name in sorted(want.files):
        g, w = got[name], want[name]
        if g.shape != w.shape:
            d.hard.append(f"npz/{name}: shape {g.shape} vs {w.shape}")
            continue
        if g.dtype.kind not in "fiu":
            if not (g == w).all():
                d.hard.append(f"npz/{name}: values differ")
            continue
        delta = float(np.max(np.abs(g.astype(float) - w.astype(float))))
        scale = max(float(np.max(np.abs(w.astype(float)))), NEAR_ZERO)
        rel = delta / scale
        d.numbers += g.size
        if rel > RELATIVE:
            d.hard.append(f"npz/{name}: max relative difference {rel:.2e}")
        if rel > d.worst:
            d.worst, d.worst_at = rel, f"npz/{name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(REPLAYS))
    ap.add_argument("--skip-slow", action="store_true",
                    help="skip the two that resample")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for name, spec in REPLAYS.items():
            print(f"{name:14s} {'(slow) ' if spec.get('slow') else ''}"
                  f"{spec['run'][0]}")
        return
    names = a.only or [n for n, s in REPLAYS.items()
                       if not (a.skip_slow and s.get("slow"))]
    WORK.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in names:
        spec = REPLAYS[name]
        start = time.perf_counter()
        run = subprocess.run([sys.executable, "-I", *spec["run"]], cwd=ROOT,
                             capture_output=True, text=True)
        if run.returncode != 0:
            print(f"{name:14s} REPLAY FAILED\n"
                  + "\n".join("    " + l for l in run.stderr.splitlines()[-6:]))
            failed.append(name)
            continue
        d = Diff()
        for produced, archived in spec["compare"]:
            got, want = WORK / produced, ROOT / archived
            if not got.is_file():
                d.hard.append(f"{produced}: the replay wrote no such file")
                continue
            if got.suffix == ".npz":
                compare_npz(got, want, d)
            else:
                compare(json.loads(got.read_text()),
                        json.loads(want.read_text()), d)
        seconds = time.perf_counter() - start
        if d.hard:
            print(f"{name:14s} DISAGREES with the archive ({len(d.hard)} field(s))")
            for line in d.hard[:6]:
                print("    " + line)
            if len(d.hard) > 6:
                print(f"    ... and {len(d.hard) - 6} more")
            failed.append(name)
        else:
            where = f" at {d.worst_at}" if d.worst_at else ""
            print(f"{name:14s} agrees  ({d.numbers} values, largest "
                  f"disagreement {d.worst:.1e}{where}, {seconds:.0f}s)")
    print()
    if failed:
        print("REPLAY DISAGREES WITH THE ARCHIVE: " + ", ".join(failed))
        sys.exit(1)
    print(f"ALL {len(names)} ARCHIVED RECORDS RE-DERIVED AND IN AGREEMENT")


if __name__ == "__main__":
    main()
