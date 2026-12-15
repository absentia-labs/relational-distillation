# arXiv submission sheet

Every field of the submission form, ready to paste, plus the pre-flight checks
run against this package. Rules quoted here were read off arXiv's own help
pages; the URL is given for each. Anything that is a judgement rather than a
rule is marked as one.

**One thing is not verified.** See [The pdfLaTeX gap](#the-pdflatex-gap).

## Upload

Upload `work/arxiv.tar.gz`, built by `scripts/build_arxiv_submission.py`.
49 compile inputs, 0.2 MB packed.

**Select the `pdflatex` processor.** Not `latex`, not `tex`: those run the
DVI/dvips path, which cannot include the four PDF figures. arXiv retired
AutoTeX in April 2025; Submission 1.5 compiles with exactly the processor
picked in the UI and no longer infers it from the source
([submit_tex](https://info.arxiv.org/help/submit_tex.html)). Leave the TeX Live
version at the default, 2025.

Do not upload `paper.pdf`. arXiv deletes a `foo.pdf` sitting beside `foo.tex`
before compiling, treating it as a stale artifact, and a PDF built from TeX
source is not an accepted submission format at all. The builder already
excludes it.

## Fields

### Title

```
Correspondence, Not Similarity: What Transfers in Relational Distillation
```

ASCII, mixed case, no macros. arXiv forbids all-caps titles and Unicode
([prep](https://info.arxiv.org/help/prep.html#title-required)). The source
holds `\texorpdfstring{\\}{ }` after the colon to break the line on the title
page; that is a LaTeX concern and must not be pasted into the form.

### Authors

```
Fariborz Taherkhani, Rohola Zandie, Farhan Khodaee (Absentia Labs)
```

Firstname Lastname order, comma-separated, every author named, no `et al.`, no
degree suffixes. Affiliations go in parentheses, limited to a city and country
at most ([prep](https://info.arxiv.org/help/prep.html#information-fields)). All
three authors share one affiliation, so the numbered `(1)`/`(2)` form is
unnecessary. Drop the parenthesised affiliation if you would rather leave it
off; it is not required.

### Abstract

1291 characters, under arXiv's hard ceiling: *"abstracts longer than 1920
characters will not be accepted"*
([prep](https://info.arxiv.org/help/prep.html#abstract-required)).

Paste as a single paragraph. Do not add leading whitespace to any line and do
not leave blank lines — arXiv strips carriage returns *unless* they are
followed by leading whitespace, which is reserved for deliberate layout, and
wraps the abstract to 80 characters for the email announcement. Do not include
the word "Abstract".

```
Relational distillation trains a student to reproduce a teacher's pairwise similarities. Gains are usually measured against supervision alone, conflating three ingredients: a relational penalty, a specific teacher-student correspondence, and a teacher worth distilling. We separate them with a fixed readout: frozen MiniMol similarities distilled into a supervised CheMeleon encoder, every arm scored identically by TabPFN. A conditional local risk decomposition ranks donor assignments only by teacher mismatch projected through supervised curvature; where that projection annihilates same-molecule mismatch, identity is optimal. Three controls test this on 58 benchmark tasks and nine ExpansionRx transfer endpoints, five paired repetitions. Against validation-selected ordinary adaptation, real correspondence improves 42-45/58 task means and cuts primary-scale transfer error by 1.2-1.3%. Cycle-matched random guidance improves 26/58, last of seven transfer arms: the gain needs the correspondence, not the penalty. No cohort or scale resolves structural reassignment ahead of same-molecule guidance, as predicted. Both guided arms close only 18-39% of the primary-cohort gap to the frozen teacher, the strongest arm. The question is whether the correspondence is real, not the molecule.
```

This is the paper's abstract with three LaTeX-isms unwrapped: `\%` became `%`,
the en-dash ranges `42--45`, `1.2--1.3` and `18--39` became plain hyphens, and
`teacher--student` became `teacher-student`. Checked ASCII-clean — arXiv's
metadata fields accept ASCII only, and pasting from a PDF viewer is the
documented cause of the "Bad character(s) in field" error
([prep](https://info.arxiv.org/help/prep.html#bad-characters)).

One caveat on the percent sign: arXiv's current help pages say nothing about
how a bare `%` in the abstract field is handled. The only arXiv statement on it
is a 1992 changelog entry for the old abstract reformatter, implying `%` once
started a comment. That is 34 years stale and should not be relied on. If the
Preview step shows a sentence truncated at `1.2-1.3` or `18-39`, replace those
`%` signs with the word `percent`.

### Comments

```
50 pages, 4 figures. Preprint. Source, evidence records and verification suite: https://github.com/absentia-labs/prigogine-llm/tree/fariborz/relational-guidance-paper
```

arXiv asks for page and figure counts here and calls the field optional but
recommended. It rewrites URLs to a "this http URL" link, so leave no
punctuation flush against the URL — hence the sentence ends with the URL and no
period ([prep](https://info.arxiv.org/help/prep.html#information-fields)).

Do not put a copyright statement here; arXiv says to put it on the article's
front page.

### Report number, Journal reference, DOI

Leave all three empty.

- **Report-no** takes an institution-assigned publication number only, and
  Absentia Labs assigns none.
- **Journal-ref** is for work already published, needing volume, year and
  pages. A forthcoming or submitted-to note belongs in Comments instead.
- **DOI** is for a DOI resolving to another version, such as a journal copy. Do
  not enter the arXiv-assigned DOI.

### ACM class — optional, judgement

With `cs.LG` as primary, arXiv offers an ACM-class field (`cs` archives only;
`MSC-class` is `math` archives only, so it does not apply). Multiple codes are
separated by a semicolon and a space:

```
I.2.6; J.3
```

Learning; Life and Medical Sciences. A reasonable fit rather than an arXiv
requirement — the field is optional and leaving it blank costs nothing.

## Categories

**Recommended: primary `cs.LG`, cross-list `q-bio.QM`.**

arXiv's scope text reads *"Papers on all aspects of machine learning research
... including also robustness, explanation, fairness, and methodology"* and
adds that *"cs.LG is also an appropriate primary category for applications of
machine learning methods"* ([taxonomy](https://arxiv.org/category_taxonomy)).
This paper is a controlled evaluation of a distillation method plus its
application, which is both halves of that sentence. It is also the modal choice
for this shape: RankMe (arXiv:2210.02885) and Uni-Mol2 (arXiv:2406.14969) are
`cs.LG` primary, and the relational-regularizer family it generalises —
VICReg (arXiv:2105.04906), Barlow Twins (arXiv:2103.03230) — sits entirely in
`cs.*`.

`q-bio.QM` earns its cross-list more straightforwardly here than it would for a
pure methods paper: the ExpansionRx transfer endpoints and the 58 MoleculeACE
benchmark tasks are molecular potency results a quantitative-biology reader can
act on.

**`stat.ML` is the optional third.** The conditional local risk decomposition
is genuine statistical derivation, and arXiv's ML Classification Guide notes
that *"ML papers with statistical focus (new statistical methodology/derivation)
might be more appropriate for stat.ML"*
([blog, 5 Dec 2019](https://blog.arxiv.org/2019/12/05/)). But the theory here
serves the empirical contrast rather than standing alone, so it is the first
thing to cut: arXiv says *"It is rarely appropriate to add more than one or two
cross-lists"* ([cross](https://info.arxiv.org/help/cross.html)).

**How much weight this carries.** A three-way adversarial review of the category
question was run for the sibling paper (`fariborz/spectral-sampling-paper`), not
for this one. The taxonomy quotes and precedent IDs above come from that
research and were verified there; applying them to *this* paper is reasoned
judgement, not an independently verified result. Treat the recommendation
accordingly.

Two things to know either way:

- **Categories are requests, not settings.** Moderators evaluate category as
  well as content, *"may reclassify already announced papers"*, and will remove
  cross-lists judged inappropriate
  ([moderation](https://info.arxiv.org/help/moderation/index.html)).
- **Cross-lists are not part of the initial form.** arXiv's help describes
  cross-listing as something done afterwards, through *"the cross-list facility
  on your user page"* ([cross](https://info.arxiv.org/help/cross.html)).

### Endorsement

arXiv *"requires that users be endorsed before submitting their first paper to
arXiv or a new category"*, with at least one positive endorsement per
endorsement category
([endorsement](https://info.arxiv.org/help/endorsement.html)). Endorsement is
scoped by domain, generally a whole high-level subject area, so `cs`, `stat` and
`q-bio` are separate domains — a `q-bio.QM` cross-list may need its own.

One review reported an arXiv policy change dated 21 January 2026 under which an
institutional email address is no longer sufficient on its own for a new author.
That was not independently confirmed against arXiv's help pages and should be
treated as a flag to check, not as established.

## Licence

**Select `CC BY 4.0: Creative Commons Attribution`.** That is arXiv's exact
label on its licence page. The string "Creative Commons Attribution 4.0
International" is Creative Commons' own name for the licence and does not
appear in arXiv's wording
([license](https://info.arxiv.org/help/license/index.html)).

This matches `LICENSE` and `NOTICE.md` in this package.

**The choice cannot be undone.** arXiv states it twice: *"The license chosen is
irrevocable and cannot be changed"*, and the licence *"chosen for each version
is irrevocable"*. The only route to a different licence is to apply it to a
**new version** — *"different versions of the work can have different licenses"*.

Two consequences worth knowing before clicking:

- CC BY 4.0 *"allows reusers to distribute, remix, adapt, and build upon the
  material in any medium or format, so long as attribution is given"*, including
  commercially. The default arXiv perpetual non-exclusive licence instead
  *"gives limited rights to arXiv to distribute the article, and also limits
  re-use of any type from other entities or individuals"*. Both leave copyright
  with the authors.
- Metadata is CC0 regardless: the submission agreement applies *"a Creative
  Commons CC0 1.0 Universal Public Domain Dedication"* to title, authors and
  abstract
  ([submission agreement](https://info.arxiv.org/help/policies/submission_agreement.html)).

`NOTICE.md` records what CC BY 4.0 here does **not** reach — the bundled styles,
and the released ExpansionRx labels and identifiers that
`data/M53_prediction_evidence.npz` reproduces. Nothing in that exclusion list
blocks a CC BY posting of the paper itself, but read it before answering any
reuse request.

## Pre-flight checks run against this package

Each was checked against the rule on arXiv's page, not from memory.

| Check | Rule | Result |
|---|---|---|
| No `paper.pdf` in the upload | a `foo.pdf` beside `foo.tex` is deleted pre-compile | pass — builder excludes it |
| `.bbl` basename matches the main file | *"the name of the .bbl file must match the name of the main .tex file"* | pass — `paper.tex` / `paper.bbl` |
| `.bib` present | without a `.bbl`, a missing `.bib` blocks submission | pass — `references.bib` ships too |
| Styles bundled | arXiv ships stock TeX Live only and dropped publisher styles in Submission 1.5 | pass — 4 `.sty` + 1 `.bst` included |
| No `psfig.sty` | *"You may not include your own psfig.sty"* | pass — absent |
| `sections/` and `tables/` subdirectories | subdirectories are mounted read-only; `\include` from one fails because its `.aux` cannot be written | pass — `\input` throughout, no `\include` |
| Filename charset | only `a-z A-Z 0-9 _ + - . , =` accepted | pass |
| No hidden files | dotfiles *"will be deleted upon announcement"* but work in Preview | pass — `.gitignore` is author-only and not in the tarball |
| `\usepackage` inside a group | newly fatal on TeX Live 2025 | pass — none in the bundled styles |
| `anc/` holds no `.tex` | *"TeX files should not be included in the ancillary file directory"* | pass — 84 records, 0 `.tex` |
| Appendix after references | no arXiv rule against it; the known `ps2pdf` pdfmarks failure is DVI-path only | pass — not on the pdflatex path |

The four figures total 0.2 MB, inside arXiv's guidance that *"almost all figures
can easily be reduced to less than 50kB each (gzipped)"*, and far below the
34-megapixel image warning introduced in February 2026. arXiv publishes no byte
cap for the upload as a whole, only a documented automatic rejection with no
stated figure.

**The bundled styles are certified.** `data/ICML2027_STYLE_DIGESTS.json` records
the official ICML 2027 kit's own digest and each file's, downloaded 2026-12-05,
and `check_package.py` re-checks them — all five are byte-identical to the kit.
So the usual "verify the style against the official kit before submitting"
caveat does not apply to this package.

## The pdfLaTeX gap

Every delivered byte in this package was produced and checked with Tectonic
(XeTeX). **No pdfLaTeX was available where it was assembled, so the engine arXiv
will actually run has not been exercised.**

Nothing in the sources is engine-specific, and T1 encoding is set explicitly so
both engines take the same Times text. But line breaking is computed from font
metrics, and those differ between engines, so pagination can move. This document
is known to be sensitive to exactly that: `README.md` records two fixed points
one line break apart inside an arXiv URL in the reference list, and which one a
build lands on already turns on what sits beside the sources.

What to do: at the **Preview** step, check the page count. 50 pages, with the
statements beginning on page 9, the references on page 10 and the appendices on
page 14, is what this package pins for the Tectonic build. A different count in
Preview is an engine difference, not a changed document — but read the first
page and the figures before announcing, because that is the last point at which
anything can be fixed.

## Ancillary files — optional

`scripts/build_arxiv_submission.py --with-ancillary` adds the verification suite
and the locked records under `anc/`: 84 files, no `.tex`. **This takes the upload
from 0.2 MB to 11.1 MB packed**, almost all of it
`data/M53_prediction_evidence.npz` and `data/M52_donor_permutations.npz`.

Worth knowing before choosing: ancillary files are *"stored with a particular
version of an article and thus cannot be changed independently"*, are surfaced
as extra links on the abstract page, and are included in the downloadable source
tarball — not a private side channel
([ancillary_files](https://info.arxiv.org/help/ancillary_files.html)). Full text
placed there is not indexed in search.

The plain tarball is the safer default, since the branch linked in Comments
already serves all of it and can be corrected after the fact, which `anc/`
cannot. That argument is stronger here than for the sibling paper: 11 MB of
`.npz` frozen permanently into v1 buys little that the branch does not already
give, and `NOTICE.md` flags that one of those files reproduces released
ExpansionRx identifiers under terms CC BY 4.0 does not cover.
