# Correspondence, Not Similarity: What Transfers in Relational Distillation

Source, evidence records and verification scripts for the preprint. Read
`paper.pdf`; everything else here exists so its numbers can be rechecked.

Relational distillation trains a student to reproduce a teacher's pairwise
similarity structure, and reported gains are usually measured against
supervised training alone. That comparison conflates three ingredients: that
a relational penalty is present, that it carries a specific teacher--student
correspondence, and that the teacher is worth distilling at all. The paper
separates them in a fixed-readout molecular pipeline -- frozen MiniMol
similarities distilled into a supervised CheMeleon encoder, every arm scored
by one identical TabPFN v3.5 procedure -- and answers three questions:

- **The penalty alone does not explain the gain.** A cycle-matched random
  correspondence R shares the objective, teacher bank, guidance weight,
  schedule, minibatch order and cycle type of structural guidance C, and
  differs only in which molecule donates each relational target. R improves
  26/58 benchmark task means where C improves 42, and scores last of seven
  transfer arms.
- **Structural reassignment does not beat identity.** Same-molecule guidance D
  attains the lowest task-averaged MoleculeACE RMSE of any arm; every crossed
  C--D transfer interval straddles zero, on both cohorts and both scales. The local risk
  decomposition predicts this, and the mismatch it ranks by -- measured on the
  executed banks with the relation Jacobian formed, before any score is
  observed -- reproduces both the arm ordering and *which* contrasts separate.
- **Guidance recovers only part of the teacher.** The frozen teacher used
  directly beats every adapted student; guidance closes 18--39% of that gap.
  The teacher is also the only arm narrow enough for the fixed readout to hand
  every ensemble member its whole representation, which this study cannot
  separate from the gap.

## Layout

| Path | What it holds |
|---|---|
| `paper.tex`, `sections/` | the manuscript; `paper.tex` is the entry point |
| `tables/`, `figures/` | generated tables and figures, all built by `scripts/` |
| `data/` | locked evidence records: scores, predictions, permutations, audits |
| `data/m54/` | the M54 benchmark and transfer records every main result comes from, with the test locks written before scoring |
| `data/TASK_VARIATION_PLAN.json` | the task-resampling design, registered before it ran; `data/TASK_VARIATION.json` is what running it produced |
| `scripts/` | table and figure generators, and the verification suite |
| `references.bib`, `*.sty`, `*.bst` | bibliography and the supplied ICML 2027 style |
| `LICENSE`, `NOTICE.md` | CC BY 4.0, and the material it does not cover |

`paper.pdf` is 50 pages: the main text ends on page 9, the statements begin
on page 9, the references follow on page 10, and the appendices begin on
page 14. `check_package.py` reads those four numbers back out of this paragraph
and compares each with the page structure measured from the PDF, so the
sentence cannot outlive the document it describes --- it said 42 pages for
four revisions.
`MANIFEST_SHA256.json` pins a digest for every delivered file and
`BUILD_VERIFICATION.json` records the build's page structure and compiler
warnings; `scripts/build_package_manifest.py` derives both from this tree and
is the single definition of what the package delivers.

Author-facing material is retained in the repository and **not delivered**:
`author_record/` and the top-level revision notes (`REVISION_NOTES.md`,
`REVISION_M54.md`, `FINAL_REVISION_NOTES.md`, `LITERATURE_REVIEW.md`,
`THEORY_REVISION_GUIDE.md`, `FOLLOWUP_EXPERIMENTS.md`,
`REVIEW_AND_CHANGELOG.txt`). They carry superseded titles and dated internal
assessments. The manifest names each one and the reason it is held back.

## Build

```bash
tectonic -X compile --keep-logs --keep-intermediates paper.tex
```

Build in a directory holding the delivered files and nothing else. That is
not pedantry about tidiness: this document has two fixed points one line
break apart, inside one arXiv URL in the reference list, and which one a
build lands on turns on whether files that are not inputs sit beside the
sources. Adding any single unused file to the delivered set moves it, and
which file makes no difference. The sources, `paper.bbl` and the final
`paper.aux` are byte-identical either way, so nothing inside the build says
which one you got. `scripts/clean_rebuild_check.py` is the check, and its
`--install` is how the shipped PDF is made: it builds in an empty directory
from the delivered list and copies the result back with the log and
intermediates of that same build. Note that `paper.bbl` ships and is an
input, so a rebuild should not delete it; `--keep-intermediates` is what
leaves the copy `check_references.py` reads.

`latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex` built this
source too, as did PDFLaTeX, BibTeX, PDFLaTeX in Overleaf with `paper.tex`
selected -- but that was checked once at `554da61c` and has not been
repeated, and neither is installed in the environment that produced this
build. The `compiler` attestation in `BUILD_VERIFICATION.json` records
exactly that, so do not read this line as covering the delivered PDF; the
arXiv section below says what to check at Preview instead. T1 font encoding
is set explicitly so both engines give the intended Times text. The supplied
ICML 2027 style files were byte-compared against the official ICML 2027 kit;
`data/ICML2027_STYLE_DIGESTS.json` records the kit's own digest and each
file's, and `check_package.py` re-checks them. The paper is a preprint, not
an ICML submission; the style is kept because the document was written
against it and the record pins which version.

## arXiv

```bash
python3 -I scripts/build_arxiv_submission.py                   # work/arxiv.tar.gz
python3 -I scripts/build_arxiv_submission.py --with-ancillary  # records too, under anc/
```

The tarball is the delivered set filtered to what a LaTeX run reads, taken
from `MANIFEST_SHA256.json` rather than from a second list, so a new source
file cannot be left out by being added in only one place. `paper.pdf` is
deliberately not in it: arXiv builds its own, and uploading one beside the
sources is how a listing ends up serving a PDF the sources no longer
produce.

**Select the `pdflatex` processor when submitting.** The figures are PDF, so
the DVI path (`latex`, `tex`) cannot include them. arXiv retired AutoTeX in
April 2025: Submission 1.5 compiles with exactly the processor chosen in the
submission UI and no longer infers it from the source, and arXiv's current
guidance is not to set `\pdfoutput` at all. Earlier revisions of this package
set it; that advice now appears only on arXiv's Legacy Submission System page.

Every delivered byte here was built with Tectonic (XeTeX). The pdfLaTeX path
is not verified, and it is the one arXiv will run, so check the page count at
arXiv's own Preview step before announcing: line breaking is a font-metric
computation, so a different pagination there is an engine difference and not a
changed document. `ARXIV_SUBMISSION.md` lists every form field and the rest of
the pre-flight checks.

The preprint footer carries a fixed date, `\preprintdate` in `paper.tex`,
rather than `\today` --- the same sources must give the same PDF, because
`clean_rebuild_check.py` compares them and the manifest pins the result.
Bump it when posting a new version.

## License

CC BY 4.0, in `LICENSE`, which holds the licence text verbatim; the
copyright notice is at the top of `NOTICE.md`. The grant covers the paper,
the scripts and the result records the scripts produced. It does not cover
the bundled LaTeX styles and bibliography style, which carry their own
notices, nor the released ExpansionRx labels, structures and identifiers
that `data/M53_prediction_evidence.npz` reproduces so the arithmetic can be
rechecked. `NOTICE.md` lists each exclusion and where its terms come from.

`build_arxiv_submission.py` does not put `LICENSE` in the upload, because the
tarball holds compile inputs only; set the licence on arXiv's own submission
form to CC BY 4.0 so the posting matches this repository.

## Verify

Analysis needs Python 3.10+ with the packages in `requirements-analysis.txt`.
Each script prints a JSON verdict and exits nonzero on any failure.

```bash
python3 -I scripts/check_package.py            # delivered digests, page budget, fonts, local-path leaks
python3 -I scripts/build_package_manifest.py --check   # the two records still describe this tree
python3 -I scripts/check_source.py             # LaTeX hygiene and label use
python3 -I scripts/check_references.py         # every citation resolves
python3 -I scripts/audit_prose_numbers.py      # every number in the prose
python3 -I scripts/verify_results.py           # table entries against the records
python3 -I scripts/check_m53_metric_calculation.py
python3 -I scripts/verify_mismatch_closed_form.py   # the O(n d^2) identities, on random inputs
python3 -I scripts/replay_records.py           # re-derive the archived records and compare
python3 -I scripts/clean_rebuild_check.py      # the delivered files rebuild the delivered PDF
python3 -I scripts/audit_readout_coverage.py   # what the readout showed each ensemble member
```

`audit_prose_numbers.py` is the one to run first if a number in the text looks
wrong: it re-derives all 229 numeric claims in the prose from the M54 run
records in `data/m54/`, the locked records under `data/`, and
`tables/m54_mismatch.json`, under stated conventions for
relative gains, task wins and teacher-gap shares, and names any claim that
disagrees.

`replay_records.py` runs the six verifiers that produce archived records
(`verify_random_cycle.py`, `audit_m52_donor_cycles.py`, `verify_theory.py`,
`analyze_m53_crossed_uncertainty.py`, `recompute_m53_sensitivity.py`,
`bootstrap_task_variation.py`), writes
their output to `work/`, and compares it with what is delivered. It compares
values rather than digests on purpose: these records report error magnitudes
that are all meant to be zero, and a re-derivation lands a few last bits away
on a different NumPy or BLAS, which a digest cannot distinguish from a changed
result. Non-numeric fields must match exactly; near-zero values must stay near
zero; everything else must agree to 1e-9 relative. Each verifier also accepts
`--output` and never overwrites the archive.

Regenerate the tables and figures from the delivered records (the figures
need Matplotlib). All of these reproduce the delivered files byte for byte.
The figure generators suppress the PDF creation timestamp, so that does not
depend on when you run them -- but it does depend on the Matplotlib version,
because the tight bounding box is computed from font metrics that move
between releases. All four delivered figures were built with **Matplotlib
3.11.2**; on another version expect a figure that is visually the same and a
few points different in size, which is a version difference and not a
changed figure:

```bash
python3 -I scripts/build_m54_tables.py
python3 -I scripts/build_m54_longtable.py
python3 -I scripts/build_m54_figure.py --out figures/guidance_evidence.pdf
python3 -I scripts/build_method_schematic.py
```

`verify_mismatch_identity.py` and `build_mismatch_diagnostic.py` check the
mismatch closed forms against materialized definitions. They read the encoder
and teacher feature banks, which run to tens of gigabytes and are not
delivered, so they need `--m52` and `--m54` pointed at the original run
directories. `audit_readout_coverage.py --m54` likewise re-derives its record
from the prediction receipts in that directory; with no argument it checks the
delivered record's own arithmetic instead. `verify_mismatch_closed_form.py`, in the list above, checks the
same two identities on random inputs and needs nothing but NumPy, so the
algebra is verifiable from this package even though the measurement is not.

## What verification does and does not cover

These scripts recheck archived scoring, the objective identities, the control
constructions, the delivered bytes and the arithmetic of every sentence. They
do **not** replay neural fitting
or TabPFN inference, re-evaluate from raw test predictions, reconstruct the
original split boundaries, or audit upstream pretraining exposure. Digests
document internal consistency; they are not evidence of chronology or of the
absence of prior test exposure. The resampling intervals are crossed
repetition--scaffold percentile intervals over a fixed evaluation population,
reported as such in the paper, and the task-win counts are descriptive -- tasks
share molecular populations and repetitions reuse each task's published test
population, so they are not independent Bernoulli trials and carry no
*p*-values.
