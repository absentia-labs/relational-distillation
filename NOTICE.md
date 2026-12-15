# What the license covers, and what it does not

Copyright (c) 2026 Fariborz Taherkhani, Rohola Zandie and Farhan Khodaee,
Absentia Labs.

`LICENSE` places this work under **CC BY 4.0**, and holds that licence's
text verbatim with nothing prepended, so that GitHub and other tooling
detect it; the copyright notice above and the exclusions below live here
instead. That grant reaches only what the authors wrote and may license: the
paper (`paper.tex`, `sections/`, `tables/`, `figures/`, `paper.pdf`), the
scripts in `scripts/`, the README, and the result records in `data/` that
those scripts produced.

The items below are distributed here but belong to others, and the CC BY 4.0
grant does not extend to them. CC's own guidance asks a licensor to mark such
material; this file is that marking.

## LaTeX styles and bibliography style

| File | Holder and terms |
|---|---|
| `icml2027.sty` | ICML 2027 author kit. Modified by Hanze Dong, Alberto Bietti, Felix Berkenkamp and Johan Larsson, 2025. Distributed with the kit for preparing ICML submissions; `data/ICML2027_STYLE_DIGESTS.json` pins the digests this copy was byte-compared against. |
| `icml2027.bst` | © 2010 Hal Daumé III; © 1993–2007 Patrick W. Daly. |
| `algorithm.sty`, `algorithmic.sty` | © 1994 Peter Williams. |
| `fancyhdr.sty` | © 1994–2025 Pieter van Oostrum, under the LaTeX Project Public License, version 1.3 or later. |

Each file carries its own notice in its header; those headers are the
authority, not this table.

## Third-party measurements inside the evidence records

`data/M53_prediction_evidence.npz` is a compact export built so that the
reported scores can be recomputed without the original run artifacts. Most of
it — the `predictions`, the scaffold clustering, the permutations, the
provenance — is the authors' own output and is covered by CC BY 4.0. Three
arrays are not:

- `targets` — the released ExpansionRx test labels, 2,282 rows × 9 endpoints
- `smiles` and `molecule_names` — the structures and identifiers those rows
  refer to

Those come from the OpenADMET-ExpansionRx released challenge distribution
(Zenodo, <https://doi.org/10.5281/zenodo.21504733>) and are redistributed
here only so the arithmetic in the paper can be checked. They remain under
whatever terms that release carries; the authors grant no rights in them.
Anyone reusing the dataset itself should take it from the Zenodo record
rather than from this copy.

The benchmark records are different, and cleaner: `data/official_scores.csv`
and `data/method_comparison.csv` hold task names and the authors' own scores,
with no structures and no labels in them. What belongs to others there is the
task definitions and their published test populations, which are
MoleculeACE's and Polaris/TDC's; nothing of those datasets is reproduced in
this repository.

## Attribution

If you use the covered material, cite the paper:

> Fariborz Taherkhani, Rohola Zandie and Farhan Khodaee. *Correspondence, Not
> Similarity: What Transfers in Relational Distillation.* Preprint, 2026.

## A note on the scripts

CC BY 4.0 is a content license. Creative Commons does not recommend it for
software, because it carries no patent grant and says nothing about source
versus object form. The scripts here are verification tooling for this
paper's numbers rather than a library meant to be built on, which is why they
sit under the same license as the rest. If you want to reuse them as
software, ask the authors for terms that suit that better.
