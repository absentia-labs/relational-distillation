#!/usr/bin/env python3
"""Define what the supplement ships, and derive its two integrity records.

`MANIFEST_SHA256.json` pins a SHA-256 per shipped file and
`BUILD_VERIFICATION.json` states the page structure and compiler warnings that
`check_package.py` asserts. Both go stale the moment the paper changes, and a
hand-maintained manifest is how a package ends up describing a paper that no
longer exists -- the delivered one listed 117 files at a 38-page draft under a
title two revisions old. So the ship set is declared here, once, and both
records are derived from the tree. SUPERSEDED_TITLES below holds substrings,
assembled rather than spelled out: a shipped file that contains any of them is
still describing an older paper, and a literal here would match this file.

Excluded, and why:

  * `author_record/` and the top-level revision notes are author-facing. They
    carry superseded titles, name review dates and describe the package as a
    working copy, and some name campaigns this paper does not report. They
    stay out of the delivered set.
  * A figure ships only if some source file includes it by name. Deriving
    that instead of shipping `figures/` wholesale keeps an unused or stale
    rendering from drifting into the package, and makes a figure the paper
    needs but that is missing from disk a hard error rather than a build
    failure for whoever opens the ZIP.
  * LaTeX leftovers (.aux, .log, .blg) and caches are build output. `.bbl`
    is build output too, but arXiv does not run BibTeX, so the submission has
    to carry it and it ships; `clean_rebuild_check.py` still remakes it from
    `references.bib` and compares the result.
  * `paper.pdf` ships but its bytes are not pinned: a fresh LaTeX run changes
    PDF metadata without changing a word, which `check_package.py` says too.

Usage:

    python3 -I scripts/build_package_manifest.py            # rewrite both records
    python3 -I scripts/build_package_manifest.py --check     # verify, write nothing

`--check` exits nonzero on any difference and names what moved, so it can run
in the verification sweep alongside `check_package.py`.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Author-facing: retained in the repository, never delivered.
AUTHOR_ONLY_DIRS = {"author_record", "__pycache__", "work"}
AUTHOR_ONLY_FILES = {
    "FINAL_REVISION_NOTES.md": "revision note, 24 Nov 2026, superseded title",
    "REVISION_NOTES.md": "revision note for an earlier draft",
    "REVISION_M54.md": "working note: what changed and what is left",
    "LITERATURE_REVIEW.md": "self-described author-facing note",
    "THEORY_REVISION_GUIDE.md": "author guide; the appendix carries this for readers",
    "FOLLOWUP_EXPERIMENTS.md": "proposed follow-ups, not results",
    "REVIEW_AND_CHANGELOG.txt": "internal review with dated assessments",
    ".gitignore": "repository bookkeeping",
    # Generators for campaigns this paper does not report. They read records
    # the package does not contain, so shipping them would point a reader at
    # results that are not here.
    "scripts/build_m56_table.py": "generator for a campaign not reported here",
    "scripts/build_m58_table.py": "generator for a campaign not reported here",
    "scripts/build_m59_table.py": "generator for a campaign not reported here",
    "tables/m52_all_tasks_longtable.tex":
        "superseded by tables/m54_all_tasks_longtable.tex, which the paper uses",
}
# .bbl is a build output but arXiv does not run BibTeX, so the submission
# must carry it. clean_rebuild_check.py still remakes it from references.bib.
BUILD_OUTPUT_SUFFIXES = {".aux", ".log", ".blg", ".out", ".pyc", ".synctex"}
FIGURE_DIR = "figures"
# Body pages, excluding the statements, references and appendices. This was
# the ICML 8-page limit while the paper was a conference submission. As a
# preprint no venue imposes one, so it is a self-imposed budget: a guard
# against the body quietly growing, not a rule anyone else enforces. Raising
# it is a decision to make deliberately and to record here.
BODY_PAGE_BUDGET = 10

# Shipped, but bytes not pinned.
UNPINNED = {"paper.pdf", "MANIFEST_SHA256.json", "BUILD_VERIFICATION.json"}

# A shipped file must not name a title the paper no longer carries.
SUPERSEDED_TITLES = [
    " ".join(["Gains and", "Limits of", "Donor", "Reassignment"]),
    " ".join(["Structure-Guided", "Relational", "Distillation"]),
    " ".join(["Relational", "Guidance for", "Molecular", "Prediction"]),
]
TEXTUAL = {".tex", ".md", ".txt", ".bib", ".py", ".json", ".csv"}

# Narrative claims a script cannot re-derive. They are carried forward and
# named as attestations so a reader can tell them from measurements; a page
# count inside one is rejected, because page counts are measured.
ATTESTED = ("compiler", "remaining_warnings", "visual_review",
            "official_style_verification", "scope_limit")
PAGE_CLAIM = re.compile(r"\b\d+\s+(?:manuscript\s+|main\s+)?pages?\b", re.I)

# A third class, between a measurement and an attestation: a check that was
# executed once, at a named revision, and a fact about the originally uploaded
# inputs. These are carried forward, like attestations, and for the same
# reason -- running them again is not free, or no longer possible. What is not
# safe is carrying forward a field nobody declared: `compiled_references` read
# 58 through two revisions that added citations, because it was absent from
# `measured_fields` and so was copied from the previous record every time. The
# measured set is now derived from the measurements themselves, and whatever
# survives besides must appear here, with what it is about:
#
#   "pdf"       the rendered document: current while paper.pdf is unchanged
#   a tuple     the delivered records the check read, by path prefix
#   "checked"   every number in it is tied to a delivered record by
#               `check_package.py`, which a reader runs, so carrying it
#               forward cannot hide drift and no stamp is needed
#   "upload"    the original upload, which is history and is not on disk here
#
# Either of the first two states the revision it was verified at and the
# digest of what it was verified against, exactly as an attestation does, and
# is reported as not re-verified once that digest moves. A prefix that matches
# nothing the manifest ships is an error, so the dependency list cannot
# quietly come to name files that are no longer delivered.
CARRIED = {
    "clean_rebuild": "pdf",
    "numeric_review": ("data/M53_prediction_evidence.npz",
                       "data/M53_endpoint_results.csv", "data/m53_crossed/"),
    "other_checks": "checked",
    "input_zip_sha256": "upload",
    "input_data_files_unchanged_byte_for_byte": "upload",
}

# Fields the record keeps about itself.
BOOKKEEPING = {"attestations", "attestations_not_re_verified_at_this_revision",
               "records_not_re_verified_at_this_revision", "generated_by",
               "measured_fields"}


def git_tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout.split("\n")
    return [n for n in (s.strip() for s in out) if n]


def included_figures():
    """The figures some source file asks LaTeX to load."""
    used = set()
    for tex in [ROOT / "paper.tex", *sorted((ROOT / "sections").glob("*.tex"))]:
        for m in re.finditer(r"\\includegraphics\s*(?:\[[^]]*\])?\{([^}]*)\}",
                             tex.read_text()):
            used.add(m.group(1).strip())
    missing = [f for f in sorted(used) if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit("the paper includes figures that are not on disk: "
                         + ", ".join(missing))
    return used


def ship_set():
    """Every tracked file the supplement delivers, sorted."""
    figures = included_figures()
    keep = []
    for name in git_tracked():
        p = Path(name)
        if set(p.parts) & AUTHOR_ONLY_DIRS:
            continue
        if name in AUTHOR_ONLY_FILES or p.suffix in BUILD_OUTPUT_SUFFIXES:
            continue
        if p.parts[0] == FIGURE_DIR and name not in figures:
            continue
        if not (ROOT / p).is_file():
            continue
        keep.append(name)
    return sorted(set(keep) | figures)


def withheld():
    """Every tracked file the supplement does not deliver, and why.

    `ship_set` drops files for four different reasons and the manifest used
    to name only two of them, so a tracked figure no source includes, or a
    build output, left no trace in the record at all. A reader comparing
    `git ls-files` against the manifest would find those files in neither
    list. Deriving the withheld set by difference instead of restating the
    rules keeps the two exhaustive by construction: a tracked file is either
    delivered or named here.
    """
    figures = included_figures()
    shipped = set(ship_set())
    out = {}
    for name in git_tracked():
        if name in shipped or not (ROOT / name).is_file():
            continue
        q = Path(name)
        if set(q.parts) & AUTHOR_ONLY_DIRS:
            out[sorted(set(q.parts) & AUTHOR_ONLY_DIRS)[0] + "/"] = "author-facing"
        elif name in AUTHOR_ONLY_FILES:
            out[name] = AUTHOR_ONLY_FILES[name]
        elif q.suffix in BUILD_OUTPUT_SUFFIXES:
            out[name] = "build output, remade from source by a clean rebuild"
        elif q.parts[0] == FIGURE_DIR and name not in figures:
            out[name] = "no source file includes this figure"
        else:
            raise SystemExit("a tracked file is neither delivered nor "
                             "explained: " + name)
    return out


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def stale_titles(names):
    """Shipped files still naming a superseded title."""
    hits = []
    for name in names:
        if Path(name).suffix not in TEXTUAL:
            continue
        text = (ROOT / name).read_text(errors="replace")
        for title in SUPERSEDED_TITLES:
            if title in text:
                hits.append((name, title))
                break
    return hits


def unfilled_placeholders(names):
    """Shipped files still carrying a value nobody has supplied yet.

    The corresponding-author address is the one field in this paper that no
    record can derive and no rebuild can catch: a wrong one still compiles,
    still passes every digest, and is what a reader would write to. So the
    placeholder is spelled with a marker that cannot occur in a real value,
    and the package refuses to describe itself as complete while one is
    present. Assembled rather than written out, so this file does not match
    its own scan.
    """
    marker = "PLACE" + "HOLDER"
    hits = []
    for name in names:
        if Path(name).suffix not in TEXTUAL:
            continue
        if marker in (ROOT / name).read_text(errors="replace"):
            hits.append(name)
    return sorted(hits)


def inputs_newer_than(target):
    """Sources whose mtime postdates `target` -- i.e. that it cannot describe."""
    if not (ROOT / target).is_file():
        raise SystemExit(f"{target} is missing; build with "
                         "`tectonic -X compile --keep-logs paper.tex`")
    stamp = (ROOT / target).stat().st_mtime
    sources = [ROOT / "paper.tex", ROOT / "references.bib",
               *sorted((ROOT / "sections").glob("*.tex")),
               *sorted((ROOT / "tables").glob("*.tex")),
               *(ROOT / f for f in sorted(included_figures()))]
    return [str(f.relative_to(ROOT)) for f in sources
            if f.is_file() and f.stat().st_mtime > stamp + 1]


def require_fresh(target):
    """Refuse to record a measurement from a build that predates the sources.

    `paper.log` is the only witness to the compiler warning counts, and
    tectonic writes it only under --keep-logs, so it silently survives source
    edits. A stale log once recorded zero overfull boxes for a body that had
    been rewritten three times since.
    """
    behind = inputs_newer_than(target)
    if behind:
        raise SystemExit(
            f"{target} predates {len(behind)} source file(s) and cannot "
            f"describe this paper: {', '.join(behind[:4])}"
            + (f", ... (+{len(behind) - 4})" if len(behind) > 4 else "")
            + "\n  rebuild: tectonic -X compile --keep-logs paper.tex")


def page_structure():
    """Where the body ends and the references and appendices begin."""
    from pypdf import PdfReader
    reader = PdfReader(ROOT / "paper.pdf")
    pages = [(reader.pages[i].extract_text() or "") for i in range(len(reader.pages))]

    def first(mark):
        for i, text in enumerate(pages, 1):
            if mark in text:
                return i
        return None

    impact = first("Impact Statement")
    # The body runs up to the Impact Statement heading. It may share that
    # heading's page, which is fine as long as the page is within the limit;
    # a page number alone is not body text.
    head = [w for w in pages[impact - 1].split("Impact Statement")[0].split()
            if not w.isdigit()]
    body_last = impact - 1 if len(head) <= 3 else impact
    past = 0
    if body_last > BODY_PAGE_BUDGET:
        for i in range(BODY_PAGE_BUDGET + 1, impact):
            past += len([w for w in pages[i - 1].split() if not w.isdigit()])
        past += max(0, len(head) - 3)
    return {
        "pdf_pages": len(pages),
        "main_text_last_page": body_last,
        "impact_statement_page": impact,
        "references_begin_page": first("References"),
        "appendices_begin_page": first("Proofs and Objective Details"),
        "body_words_spilling_past_the_limit": past,
    }


def log_warnings():
    text = (ROOT / "paper.log").read_text(errors="replace")
    # The log must come from the build that made this PDF. mtimes alone would
    # not say so, but the log states its own page count.
    stated = re.search(r"Output written on \S+ \((\d+) pages?", text)
    pages = page_structure()["pdf_pages"]
    if not stated or int(stated.group(1)) != pages:
        raise SystemExit(
            f"paper.log reports {stated.group(1) if stated else 'no'} pages but "
            f"paper.pdf has {pages}: the log is from another build\n"
            "  rebuild: tectonic -X compile --keep-logs paper.tex")
    return {
        "latex_errors": len(re.findall(r"^! ", text, re.M)),
        "overfull_boxes": len(re.findall(r"Overfull \\[hv]box", text)),
        "underfull_boxes": len(re.findall(r"Underfull \\[hv]box", text)),
        "undefined_references_or_citations":
            len(re.findall(r"(?:Citation|Reference)[^\n]*undefined", text)),
    }


def compiled_references():
    """How many references the built document prints.

    Counted off `paper.bbl`, exactly as `check_references.py` parses it, so
    the two records cannot disagree about the bibliography the paper ships.
    tectonic writes the file only under --keep-intermediates, which is why
    `check_references.py` asks for that flag too.
    """
    bbl = ROOT / "paper.bbl"
    if not bbl.is_file():
        raise SystemExit(
            "paper.bbl is missing, so the printed reference count cannot be "
            "measured\n  rebuild: tectonic -X compile --keep-logs "
            "--keep-intermediates paper.tex")
    keys = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl.read_text())
    assert len(set(keys)) == len(keys), "paper.bbl lists a reference twice"
    return {"compiled_references": len(keys)}


def font_audit():
    """Type 3 fonts and unembedded fonts both reproduce badly in print."""
    from pypdf import PdfReader
    reader = PdfReader(ROOT / "paper.pdf")
    type3, unembedded, seen = [], [], set()
    for page in reader.pages:
        fonts = (page.get("/Resources") or {}).get("/Font") or {}
        for key in list(fonts):
            try:
                font = fonts[key].get_object()
            except Exception:
                continue
            name = str(font.get("/BaseFont", key))
            if name in seen:
                continue
            seen.add(name)
            if font.get("/Subtype") == "/Type3":
                type3.append(name)
            desc = font.get("/FontDescriptor")
            desc = desc.get_object() if desc else {}
            if desc and not any(k in desc for k in
                                ("/FontFile", "/FontFile2", "/FontFile3")):
                unembedded.append(name)
    return {"fonts_in_pdf": len(seen),
            "type3_fonts": sorted(type3),
            "fonts_not_embedded": sorted(unembedded)}


def leak_scan(names):
    """Delivered files must not carry a path from the machine that built them.

    This replaces the double-blind author scan. The paper is a preprint with
    a named author block, so a scan for the authors' names would fire on the
    title page by design and tell a reader nothing. A local filesystem path
    is different: it is still both a privacy leak and a reproducibility bug,
    and nothing in a delivered file should contain one.

    The strings searched for are derived from this checkout's own location
    and are never written into the record. A path is also searched for in
    the PDF, where a graphics tool can embed one without it appearing in any
    source file.
    """
    needles = [str(Path.home())]
    for base in (ROOT, Path(sys.prefix)):
        needles.append(str(base))
        parts = base.resolve().parts
        if len(parts) > 2:
            needles.append(str(Path(*parts[:3])))
    needles = sorted({n for n in needles if n and n != "/"})
    hits = []
    for name in names:
        if Path(name).suffix not in TEXTUAL:
            continue
        text = (ROOT / name).read_text(errors="replace")
        for needle in needles:
            if needle and needle in text:
                hits.append(name)
                break
    pdf = (ROOT / "paper.pdf").read_bytes()
    pdf_hits = sum(1 for n in needles
                   if n and n.encode("latin-1", "ignore") in pdf)
    return {"delivered_files_scanned": sum(1 for n in names
                                           if Path(n).suffix in TEXTUAL),
            "patterns_searched": len(needles),
            "files_naming_a_local_path": sorted(hits),
            "local_path_strings_found_in_pdf": pdf_hits}


def records(revision):
    names = [n for n in ship_set() if n not in UNPINNED]
    manifest = {
        "revision": revision,
        "algorithm": "SHA-256",
        "shipped_without_a_pinned_digest": sorted(UNPINNED),
        "figures_delivered_because_the_sources_include_them":
            sorted(included_figures()),
        "retained_but_not_delivered": dict(sorted(withheld().items())),
        "files": {n: sha(n) for n in names},
    }
    require_fresh("paper.pdf")
    require_fresh("paper.log")
    title = re.search(r"\\icmltitle\{(.*?)\}\n", (ROOT / "paper.tex").read_text(), re.S)
    previous = json.loads((ROOT / "BUILD_VERIFICATION.json").read_text())
    build = {k: v for k, v in previous.items()
             if k not in ("title",) and k not in ATTESTED}
    attested = previous.get("attestations") or {
        k: previous[k] for k in ATTESTED if k in previous}
    shapeless = [k for k, v in attested.items()
                 if not (isinstance(v, dict) and {"claim", "made_at"} <= set(v))]
    if shapeless:
        raise SystemExit("every attestation needs a claim and the revision it "
                         "was made at: " + ", ".join(sorted(shapeless)))
    offenders = [k for k, v in attested.items() if PAGE_CLAIM.search(v["claim"])]
    if offenders:
        raise SystemExit(
            "an attestation names a page count, which goes stale silently; "
            "page structure is measured, so state the claim without one: "
            + ", ".join(sorted(offenders)))
    build["attestations"] = attested
    # An attestation about the rendered document may carry the PDF digest it
    # was made against. Those stay current while the PDF is byte-identical,
    # because a commit that changes only a script cannot invalidate a visual
    # pass. The rest go stale at the next revision, which is the safe default.
    pdf_now = sha("paper.pdf")
    def over(prefixes):
        """One digest over the manifest entries a claim depends on."""
        picked = sorted((n, d) for n, d in manifest["files"].items()
                        if any(n.startswith(x) for x in prefixes))
        if not picked:
            raise SystemExit("an attestation depends on files the manifest "
                             "does not carry: " + ", ".join(prefixes))
        return hashlib.sha256(
            "\n".join("%s %s" % nd for nd in picked).encode()).hexdigest()

    # A claim stays current while the thing it is about is unchanged: the
    # rendered document for a visual or build claim, or a named set of
    # delivered files for a claim about them. Otherwise it goes stale at the
    # next revision, which is the safe default.
    def current(v):
        if v["made_at"] == revision:
            return True
        if v.get("pdf_sha256"):
            return v["pdf_sha256"] == pdf_now
        if v.get("depends_on"):
            return v.get("depends_sha256") == over(v["depends_on"])
        return False

    build["attestations_not_re_verified_at_this_revision"] = sorted(
        k for k, v in attested.items() if not current(v))
    for drop in ("font_review", "anonymity_review",
                 # Renamed when the paper stopped being a blind submission
                 # and the 8-page venue limit stopped applying. Dropping the
                 # old keys keeps a stale measurement from riding along in
                 # the record beside the new one.
                 "anonymity_scan", "icml_main_text_limit"):
        build.pop(drop, None)   # now measured, below
    measured = {
        "revision": revision,
        "main_text_page_budget": BODY_PAGE_BUDGET,
        "manifest_files": len(names),
        "author_record_delivered": False,
        "pdf_sha256": pdf_now,
        "font_audit": font_audit(),
        "local_path_scan": leak_scan(names),
        "files_with_an_unfilled_placeholder": unfilled_placeholders(names),
        **page_structure(), **log_warnings(), **compiled_references(),
    }
    # The body over the limit is a submission-invalidating condition, and
    # until now it was only reported: the record carried the spilled word
    # count and the build went on. A two-word edit in the introduction is
    # enough to push the conclusion onto a ninth page, which is how this was
    # found, so the number is now a gate.
    spill = measured["body_words_spilling_past_the_limit"]
    if spill:
        raise SystemExit(
            f"the body runs to page {measured['main_text_last_page']} and "
            f"the budget is {BODY_PAGE_BUDGET}: {spill} words of body text sit "
            "past it. Shorten the body, or raise BODY_PAGE_BUDGET on purpose.")
    if title:
        clean = re.sub(r"\\texorpdfstring\{[^}]*\}\{([^}]*)\}", r"\1", title.group(1))
        measured["title"] = " ".join(clean.split())
    # Whatever the previous record holds that is neither measured just above
    # nor an attestation is carried forward unchanged, so it has to be a
    # declared carry that states when it was verified. An undeclared one
    # would survive as a measured-looking number nothing re-measures.
    carried = sorted(set(build) - set(measured) - BOOKKEEPING)
    undeclared = [k for k in carried if k not in CARRIED]
    if undeclared:
        raise SystemExit(
            "the previous build record holds fields this script neither "
            "measures nor declares as carried forward: "
            + ", ".join(undeclared)
            + "\n  measure them above, or declare them in CARRIED")
    stale = []
    for key in carried:
        about, value = CARRIED[key], build[key]
        if about == "upload":
            continue                      # not re-verifiable here; see CARRIED
        if about == "checked":
            if key not in (ROOT / "scripts/check_package.py").read_text():
                raise SystemExit(
                    f"{key} is carried forward as checked elsewhere, but "
                    "check_package.py does not name it")
            continue
        if not (isinstance(value, dict) and value.get("verified_at_revision")):
            raise SystemExit(f"{key} is carried forward without saying which "
                             "revision it was verified at")
        if about == "pdf":
            unchanged = value.get("pdf_sha256") == pdf_now
        else:
            unchanged = value.get("depends_sha256") == over(about)
        if value["verified_at_revision"] != revision and not unchanged:
            stale.append(key)
    build["records_not_re_verified_at_this_revision"] = stale
    build.update(measured)
    build["generated_by"] = "scripts/build_package_manifest.py"
    build["measured_fields"] = sorted(measured)
    return manifest, build


def report_check(manifest, build):
    bad = []
    live = json.loads((ROOT / "MANIFEST_SHA256.json").read_text())
    live_files = live.get("files", {})
    if live_files != manifest["files"]:
        groups = (
            ("not listed", sorted(set(manifest["files"]) - set(live_files))),
            ("listed but not shipped", sorted(set(live_files) - set(manifest["files"]))),
            ("digest changed", sorted(n for n in set(live_files) & set(manifest["files"])
                                      if live_files[n] != manifest["files"][n])),
        )
        bad.append("manifest: " + ", ".join(f"{len(g)} {label}" for label, g in groups))
        for label, group in groups:
            for name in group[:6]:
                bad.append(f"    {label}: {name}")
            if len(group) > 6:
                bad.append(f"    ... and {len(group) - 6} more {label}")
    live_build = json.loads((ROOT / "BUILD_VERIFICATION.json").read_text())
    for key in ("pdf_pages", "main_text_last_page", "impact_statement_page",
                "appendices_begin_page", "overfull_boxes", "latex_errors",
                "undefined_references_or_citations",
                "body_words_spilling_past_the_limit",
                "compiled_references", "title"):
        if live_build.get(key) != build[key]:
            bad.append(f"build record {key}: recorded {live_build.get(key)!r}, "
                       f"measured {build[key]!r}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify the records against the tree; write nothing")
    ap.add_argument("--revision", default=None,
                    help="revision label (default: the current git short SHA)")
    a = ap.parse_args()

    revision = a.revision or subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True).stdout.strip()
    manifest, build = records(revision)

    bad = report_check(manifest, build) if a.check else []
    stale = stale_titles(manifest["files"])
    if stale:
        bad += [f"shipped file names a superseded title: {n} -- {t!r}"
                for n, t in stale]

    if bad:
        print("PACKAGE RECORDS ARE STALE")
        print("\n".join("  " + line for line in bad))
        sys.exit(1)

    summary = (f"{len(manifest['files'])} pinned + {len(UNPINNED)} unpinned files, "
               f"{build['pdf_pages']} pages, body ends on page "
               f"{build['main_text_last_page']}, {build['overfull_boxes']} overfull")
    if a.check:
        print("package records current: " + summary)
        return

    (ROOT / "MANIFEST_SHA256.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    (ROOT / "BUILD_VERIFICATION.json").write_text(
        json.dumps(build, indent=1, sort_keys=True) + "\n")
    held = len(AUTHOR_ONLY_FILES) + sum(
        1 for n in git_tracked() if set(Path(n).parts) & AUTHOR_ONLY_DIRS)
    print(f"wrote MANIFEST_SHA256.json and BUILD_VERIFICATION.json at {revision}")
    print(f"  {summary}")
    print(f"  {held} author-facing files retained and not delivered")


if __name__ == "__main__":
    main()
