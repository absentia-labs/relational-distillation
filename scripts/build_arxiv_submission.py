#!/usr/bin/env python3
"""Assemble the arXiv submission tarball from the delivered package.

arXiv compiles what you upload. It does not run BibTeX, it ignores a
`anc/` directory when compiling but serves its contents from the abstract
page, and it refuses a submission whose top level it cannot make sense of.
So the upload is not the repository: it is the TeX inputs, the figures the
sources actually include, and `paper.bbl`.

What goes in is derived from `MANIFEST_SHA256.json`, not listed here, so a
source file added to the paper cannot be left out of the upload by
forgetting to add it twice. The manifest's own figure rule already drops a
rendering no source includes.

    python3 -I scripts/build_arxiv_submission.py
    python3 -I scripts/build_arxiv_submission.py --with-ancillary

`--with-ancillary` adds the records and scripts under `anc/`, which makes
the arXiv entry verifiable on its own rather than by following a link. It
costs about 12 MB of the 50 MB arXiv allows, and it is the right choice if
the repository might move; the default leaves them out because the paper's
availability statement names the repository for them.

The tarball is written to `work/`, which the package does not deliver.
"""
import argparse
import json
import os
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# arXiv compiles the top level. These are the suffixes a LaTeX run reads.
# .bib is not read by the arXiv build, which uses the .bbl, but it ships so
# that whoever downloads the source can rerun BibTeX themselves.
TEX_SUFFIXES = {".tex", ".sty", ".bst", ".bbl", ".bib", ".clo", ".cls"}
FIGURE_SUFFIXES = {".pdf", ".png", ".jpg", ".eps"}
# paper.pdf is the compiled article, not an input: uploading it beside the
# sources would make arXiv serve a stale PDF if the sources ever disagree.
NEVER_UPLOAD = {"paper.pdf", "README.md", "MANIFEST_SHA256.json",
                "BUILD_VERIFICATION.json"}


def delivered():
    path = ROOT / "MANIFEST_SHA256.json"
    if not path.is_file():
        sys.exit("MANIFEST_SHA256.json is missing; run build_package_manifest.py")
    return sorted(json.loads(path.read_text())["files"])


def split(names):
    """Compile inputs, and everything else the package delivers."""
    inputs, rest = [], []
    for name in names:
        if name in NEVER_UPLOAD:
            continue
        p = Path(name)
        if p.suffix in TEX_SUFFIXES and p.parts[0] != "scripts":
            inputs.append(name)
        elif p.parts[0] == "figures" and p.suffix in FIGURE_SUFFIXES:
            inputs.append(name)
        else:
            rest.append(name)
    return inputs, rest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-ancillary", action="store_true",
                    help="also upload the records and scripts under anc/")
    ap.add_argument("--out", type=Path, default=ROOT / "work" / "arxiv.tar.gz")
    a = ap.parse_args()

    names = delivered()
    inputs, rest = split(names)
    if "paper.tex" not in inputs:
        sys.exit("paper.tex is not in the delivered set")
    if "paper.bbl" not in inputs:
        sys.exit("paper.bbl is not delivered, and arXiv does not run BibTeX; "
                 "remove .bbl from BUILD_OUTPUT_SUFFIXES and track the file")
    missing = [n for n in inputs if not (ROOT / n).is_file()]
    if missing:
        sys.exit("delivered but not on disk: " + ", ".join(missing))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Fixed mtime and uid: the same sources must give the same tarball, or
    # there is no way to say which upload a digest refers to.
    def entry(info):
        info.mtime, info.uid, info.gid = 0, 0, 0
        info.uname, info.gname = "", ""
        return info

    uploaded = 0
    with tarfile.open(a.out, "w:gz") as tar:
        for name in inputs:
            tar.add(ROOT / name, arcname=name, filter=entry)
            uploaded += (ROOT / name).stat().st_size
        if a.with_ancillary:
            for name in rest:
                if not (ROOT / name).is_file():
                    continue
                tar.add(ROOT / name, arcname=os.path.join("anc", name),
                        filter=entry)
                uploaded += (ROOT / name).stat().st_size

    size = a.out.stat().st_size
    print(f"wrote {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out}")
    print(f"  {len(inputs)} compile inputs"
          + (f" + {len(rest)} ancillary files" if a.with_ancillary else "")
          + f", {uploaded/1e6:.1f} MB uncompressed, {size/1e6:.1f} MB packed")
    if size > 50e6:
        # arXiv publishes no byte cap -- only an automatic rejection with no
        # stated figure, and a route to request an exception. 50 MB is a
        # conservative stop, not a documented limit.
        sys.exit("over 50 MB: ask arXiv for an exception, or shrink the figures")
    print('  select the "pdflatex" processor when submitting: the figures are PDF')


if __name__ == "__main__":
    main()
