#!/usr/bin/env python3
"""Rebuild the paper from the delivered files alone, and compare the result.

The package can pass every digest check and still fail the only test that
matters to whoever opens the ZIP: that what is inside it compiles, by itself,
into the PDF it ships. A file the sources need but the manifest never listed
is invisible to `check_package.py`, because the manifest and the tree agree --
the file is simply absent from both. Building somewhere else, from the
manifest's own list and nothing more, is what catches that.

So: every delivered file is copied into an empty directory, `tectonic` runs
there, and the two PDFs are compared page by page on extracted text. PDF
metadata differs between builds and the bytes are not expected to match;
the text is.

That the comparison can fail at all is the point, and it is not hypothetical.
A build run in the working tree and a build run from the delivered files alone
disagree on one line break inside one arXiv URL in the reference list, and the
three pages around it then differ in sub-pixel glyph placement. Which of the
two a build produces turns on whether files that are not inputs sit in the
directory beside the sources: adding any one unused file to the delivered set
is enough to move it, and which file makes no difference. The source files,
`paper.bbl` and the final `paper.aux` are byte-identical either way, and so is
every line of the log except the recorded size of the XDV.

So the delivered PDF has to be the one the delivered files produce, and
`--install` is how it is made: this script builds it in an empty directory and
copies the result, with the log and intermediates of that same build, back
into the tree. Building in the working tree and shipping what comes out is the
one procedure that cannot be checked, because the check would then be run
against a PDF nobody else can make.

    python3 -I scripts/clean_rebuild_check.py [--work DIR] [--write] [--install]

`--write` records the outcome in `BUILD_VERIFICATION.json` under
`clean_rebuild`, stamped with the revision and the digest of the PDF it was
compared against, so the record goes stale by itself when the paper changes.
Needs `tectonic` and `pypdf`.
"""
import argparse
import hashlib
import os
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHOD = ("every delivered file copied into an empty directory, `tectonic -X "
          "compile` run there, and the result compared with the delivered PDF "
          "page by page on extracted text")
SCOPE = "PDF metadata can differ between builds; text content does not."


def delivered():
    """What the manifest says the package ships, built nowhere else."""
    manifest = json.loads((ROOT / "MANIFEST_SHA256.json").read_text())
    names = set(manifest["files"]) | set(manifest["shipped_without_a_pinned_digest"])
    return sorted(n for n in names if n != "paper.pdf")


def text_of(pdf):
    from pypdf import PdfReader
    return [(page.extract_text() or "") for page in PdfReader(pdf).pages]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, help="build directory; must be empty "
                    "or absent (default: a fresh temporary directory)")
    ap.add_argument("--write", action="store_true",
                    help="record the outcome in BUILD_VERIFICATION.json")
    ap.add_argument("--install", action="store_true",
                    help="copy the rebuilt PDF, and the log and intermediates "
                         "of that same build, into the tree, so the delivered "
                         "PDF is the one the delivered files produce")
    ap.add_argument("--tectonic", default=os.environ.get("TECTONIC", "tectonic"),
                    help="the tectonic binary (or set TECTONIC)")
    a = ap.parse_args()

    work = a.work or Path(tempfile.mkdtemp(prefix="clean-rebuild-"))
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        sys.exit(f"{work} is not empty: the point is to build from the "
                 "delivered files and nothing else")

    names = delivered()
    for name in names:
        src = ROOT / name
        if not src.is_file():
            sys.exit(f"the manifest lists {name}, which is not in the tree")
        dst = work / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(f"copied {len(names)} delivered files into {work}")

    binary = shutil.which(a.tectonic) or (
        a.tectonic if Path(a.tectonic).is_file() else None)
    if not binary:
        sys.exit(f"{a.tectonic} not found: pass --tectonic PATH or set "
                 "TECTONIC to the binary")
    run = subprocess.run([binary, "-X", "compile", "--keep-logs",
                          "--keep-intermediates", "paper.tex"],
                         cwd=work, capture_output=True, text=True)
    built = work / "paper.pdf"
    if run.returncode != 0 or not built.is_file():
        print(run.stdout[-4000:], run.stderr[-4000:], sep="\n")
        sys.exit("the delivered files do not compile on their own")

    # Read the delivered PDF before anything is installed over it. Copying
    # first and comparing afterwards would compare the rebuilt file with
    # itself, and the comparison would pass no matter what the sources say.
    here = text_of(ROOT / "paper.pdf")

    if a.install:
        # Order matters: the PDF and the log it is compared and measured
        # against have to come from one build, or the manifest's freshness
        # guard is comparing a PDF with another build's warning counts.
        for name in ("paper.pdf", "paper.log", "paper.aux", "paper.bbl",
                     "paper.blg"):
            src = work / name
            if src.is_file():
                shutil.copy2(src, ROOT / name)
        print("installed the rebuilt PDF and its own log and intermediates")

    there = text_of(built)
    differing = [i + 1 for i, (x, y) in enumerate(zip(here, there)) if x != y]
    same = len(here) == len(there) and not differing
    # Without --install the question is whether the delivered PDF still
    # matches its sources, so any difference is a failure. With --install the
    # rebuilt PDF becomes the delivered one by design; what the record owes
    # the reader is which pages that moved, not a verdict on the file it
    # replaced.
    ok = same or a.install
    digest = hashlib.sha256((ROOT / "paper.pdf").read_bytes()).hexdigest()
    result = {
        "method": METHOD, "scope": SCOPE,
        "status": "PASS" if ok else "FAIL",
        "pages_compared": min(len(here), len(there)),
        "pages_with_identical_extracted_text":
            min(len(here), len(there)) - len(differing),
        "pages_whose_text_differs": differing,
        "delivered_files_copied": len(names),
        "compared_against": ("the PDF this run replaced" if a.install
                             else "the delivered PDF"),
        "verified_at_revision": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True).stdout.strip(),
        "pdf_sha256": digest,
    }
    if len(here) != len(there):
        result["page_counts"] = {"delivered": len(here), "rebuilt": len(there)}
    print(json.dumps(result, indent=1, sort_keys=True))

    if a.write:
        if not ok:
            sys.exit("not recording a failed rebuild")
        path = ROOT / "BUILD_VERIFICATION.json"
        record = json.loads(path.read_text())
        record["clean_rebuild"] = result
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(f"recorded in {path.name}; regenerate the manifest next")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
