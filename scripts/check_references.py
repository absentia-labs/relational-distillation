#!/usr/bin/env python3
"""Check citation integrity and the scope of this literature revision.

This is a local consistency check, not automatic validation of scholarly claims.
It does not fetch sources or infer that a citation supports a statement.
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def without_comments(text):
    return re.sub(r"(?<!\\)%[^\n]*", "", text)

def referenced_sources(path, seen=None):
    seen = set() if seen is None else seen
    if path in seen:
        return []
    seen.add(path)
    text = without_comments(path.read_text())
    files = [(path, text)]
    for name in re.findall(r"\\(?:input|include)\{([^}]+)\}", text):
        child = ROOT / (name if name.endswith(".tex") else name + ".tex")
        assert child.is_file(), "Missing input: " + str(child)
        files.extend(referenced_sources(child, seen))
    return files

def main():
    bib = (ROOT / "references.bib").read_text()
    entry_keys = re.findall(r"(?m)^@\w+\{\s*([^,\s]+)\s*,", bib)
    duplicates = [k for k, n in Counter(entry_keys).items() if n > 1]
    assert not duplicates, "Duplicate BibTeX keys: " + repr(duplicates)
    cited = set()
    for path, text in referenced_sources(ROOT / "paper.tex"):
        assert not re.search(r"\\nocite\s*\{", text), "Uncited reference insertion: " + str(path)
        for group in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}", text):
            cited.update(k.strip() for k in group.split(","))
    undefined = cited - set(entry_keys)
    assert not undefined, "Undefined citations: " + repr(sorted(undefined))
    audit = json.loads((ROOT / "data/LITERATURE_SOURCE_AUDIT.json").read_text())
    for row in audit["sources"]:
        assert row["key"] in entry_keys, "Audit refers to missing key: " + row["key"]
        assert row["source_url"].startswith("https://")
        assert row["claim_scope"] and row["evidence_level"]
    new_keys = {r["key"] for r in audit["sources"] if r["status"] == "new_bibliography_entry"}
    assert not new_keys - cited, "New uncited entries: " + repr(sorted(new_keys - cited))
    bbl_keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", (ROOT / "paper.bbl").read_text()))
    assert cited == bbl_keys, "Compiled and source citation sets differ"
    assert len(cited) == audit["compiled_reference_count_after"]
    result = dict(status="PASS", bibliography_entries=len(entry_keys),
                  compiled_references=len(cited),
                  compiled_references_before=audit["compiled_reference_count_before"],
                  added_bibliography_entries=len(new_keys),
                  retained_entries_now_cited=sum(r["status"] == "retained_entry_newly_cited" for r in audit["sources"]),
                  checked_source_records=len(audit["sources"]), undefined_citations=0,
                  duplicate_keys=0, uncited_new_entries=0,
                  scope="Citation/link consistency; scholarly support was checked manually at the evidence levels in the source audit.")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
