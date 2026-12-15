#!/usr/bin/env python3
"""Verify the delivered package: its bytes, its page budget, its evidence.

Run before regenerating artifacts. A fresh LaTeX build can change PDF metadata
without changing scientific content, so paper.pdf's byte hash is not pinned;
everything else is. `scripts/build_package_manifest.py` writes the two records
this reads, and `--check` there reports whether they still describe the tree.

Standard library only, so it runs on a bare Python in a fresh unpack.
"""
import hashlib
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
failures = []


def require(ok, message):
    if not ok:
        failures.append(message)
    return ok


manifest = json.loads((root/'MANIFEST_SHA256.json').read_text())
build = json.loads((root/'BUILD_VERIFICATION.json').read_text())

# --- delivered bytes -------------------------------------------------------
for name, expected in manifest['files'].items():
    p = root/name
    if not require(p.is_file(), 'Missing file: '+name):
        continue
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    require(actual == expected, 'Digest mismatch: '+name)

# --- the author trail must not ship ---------------------------------------
leaked = sorted(n for n in manifest['files'] if n.split('/')[0] == 'author_record')
require(not leaked, f'author_record is in the manifest: {leaked[:3]}')
require(build['author_record_delivered'] is False,
        'the build record claims author_record is delivered')
require((root/'author_record').is_dir() or True, '')   # retained, not required

# --- page budget -----------------------------------------------------------
require(build['main_text_last_page'] <= build['main_text_page_budget'],
        f"main text ends on page {build['main_text_last_page']}, "
        f"budget {build['main_text_page_budget']}")
require(build['body_words_spilling_past_the_limit'] == 0,
        f"{build['body_words_spilling_past_the_limit']} body words spill "
        'past the last allowed page')
require(build['latex_errors'] == build['undefined_references_or_citations']
        == build['overfull_boxes'] == 0,
        f"compiler left errors {build['latex_errors']}, undefined "
        f"{build['undefined_references_or_citations']}, overfull "
        f"{build['overfull_boxes']}")

# --- the record describes this paper ---------------------------------------
title = re.search(r'\\icmltitle\{(.*?)\}\n', (root/'paper.tex').read_text(), re.S)
if require(title is not None, 'no \\icmltitle in paper.tex'):
    stated = re.sub(r'\\texorpdfstring\{[^}]*\}\{([^}]*)\}', r'\1', title.group(1))
    require(' '.join(stated.split()) == build['title'],
            f"the build record's title is not the paper's: {build['title']!r}")

# --- the README's page structure, against the measurement -----------------
# A page count written into prose goes stale silently: this one read 42
# while the PDF had grown to 46. The sentence is parsed rather than trusted.
readme = (root/'README.md').read_text()
# Each number gets its own pattern. Two keys sharing one pattern would read
# the same figure twice and silently stop checking one of them.
# \s+ rather than a space: the sentence is wrapped, so any of these phrases
# can straddle a line break, and a pattern that only matched a space would
# report the sentence missing rather than check the number in it.
for pattern, key in [(r'`paper\.pdf`\s+is\s+(\d+)\s+pages', 'pdf_pages'),
                     (r'main\s+text\s+ends\s+on\s+page\s+(\d+)',
                      'main_text_last_page'),
                     (r'statements\s+begin\s+on\s+page\s+(\d+)',
                      'impact_statement_page'),
                     (r'references\s+follow\s+on\s+page\s+(\d+)',
                      'references_begin_page'),
                     (r'appendices\s+begin\s+on\s+page\s+(\d+)',
                      'appendices_begin_page')]:
    found = re.search(pattern, readme)
    if require(found is not None,
               f'README no longer states {key.replace("_", " ")}'):
        require(int(found.group(1)) == build[key],
                f'README says {key} is {found.group(1)}, '
                f'the build record measures {build[key]}')

# --- fonts and local-path leaks, as measured ------------------------------
require(not build['font_audit']['type3_fonts'],
        f"Type 3 fonts in the PDF: {build['font_audit']['type3_fonts'][:3]}")
require(not build['font_audit']['fonts_not_embedded'],
        f"fonts not embedded: {build['font_audit']['fonts_not_embedded'][:3]}")
require(not build['local_path_scan']['files_naming_a_local_path'],
        'delivered files name a local path: '
        + str(build['local_path_scan']['files_naming_a_local_path'][:3]))
require(build['local_path_scan']['local_path_strings_found_in_pdf'] == 0,
        'the PDF contains a local-path string')
require(not build.get('files_with_an_unfilled_placeholder'),
        'a placeholder is still in the delivered files, so this package is '
        'not ready to post: '
        + str(build.get('files_with_an_unfilled_placeholder', [])[:3]))

# --- attestations are shaped and dated ------------------------------------
for key, value in build.get('attestations', {}).items():
    require(isinstance(value, dict) and {'claim', 'made_at'} <= set(value),
            f'attestation {key} lacks a claim or the revision it was made at')

# --- evidence structure ----------------------------------------------------
cycle = json.loads((root/'data/RANDOM_CYCLE_VERIFICATION.json').read_text())
crossed = json.loads((root/'data/m53_crossed/M53_crossed_uncertainty.json').read_text())
require(cycle['status'] == crossed['status'] == 'PASS',
        'an archived verification is not PASS')
require(len(crossed['analyses']) == 4, 'crossed resampling shape changed')
require(hashlib.sha256((root/'data/m53_crossed/M53_crossed_draws.npz').read_bytes()
                       ).hexdigest() == crossed['draws_sha256'],
        'the crossed draws do not match their recorded digest')
for name in ['random_cycle', 'random_cycle_proof', 'architecture',
             'crossed_uncertainty', 'mismatch']:
    require((root/'sections'/f'{name}.tex').is_file(),
            f'sections/{name}.tex is missing')

# --- the carried summaries, against the records they summarize ------------
# `other_checks` and the counts in `numeric_review` are carried forward in
# BUILD_VERIFICATION.json rather than re-measured, so each number is tied
# here to the delivered record it came from. Three of them were asserted
# against literals typed into this script instead, which is the same number
# written down twice in two files; the record is the one a reader reads.
theory = json.loads((root/'data/THEORY_VERIFICATION.json').read_text())
proofs = json.loads((root/'data/M53_prediction_provenance.json').read_text())
score_rows = (root/'data/official_scores.csv').read_text().strip().splitlines()
summaries = [
    ('other_checks', 'single_cycles', cycle['total_single_cycles'],
     'RANDOM_CYCLE_VERIFICATION.json total_single_cycles'),
    ('other_checks', 'conjugacy_classes', len(cycle['conjugacy_classes']),
     'RANDOM_CYCLE_VERIFICATION.json conjugacy_classes'),
    ('other_checks', 'constant_row_mean_examples',
     len(cycle['constant_row_mean_cases']),
     'RANDOM_CYCLE_VERIFICATION.json constant_row_mean_cases'),
    ('other_checks', 'quadratic_systems',
     theory['matrix_identities']['quadratic_system_cases'],
     'THEORY_VERIFICATION.json matrix_identities'),
    ('other_checks', 'realized_selection_cases',
     theory['selection_identities']['realized_selection_cases'],
     'THEORY_VERIFICATION.json selection_identities'),
    ('other_checks', 'prediction_vectors_verified',
     len(proofs['prediction_proofs']),
     'M53_prediction_provenance.json prediction_proofs'),
    ('other_checks', 'm52_saved_score_records', len(score_rows) - 1,
     'official_scores.csv data rows'),
    ('numeric_review', 'bootstrap_draws_per_array', crossed['draws'],
     'M53_crossed_uncertainty.json draws'),
    ('numeric_review', 'bootstrap_arrays_replayed',
     sum(a['direct_row_and_seed_duplication_checks']
         for a in crossed['analyses'].values()),
     'M53_crossed_uncertainty.json duplication checks'),
    ('numeric_review', 'direct_endpoint_repetition_scores',
     len(proofs['prediction_proofs']) * 4,
     'four scored quantities per archived prediction vector'),
]
for record, key, value, where in summaries:
    got = build[record].get(key)
    require(got == value, f'build record {record}/{key} says {got!r}, but '
                          f'{where} gives {value!r}')
# A number added to the summary later must be tied to a record too, not
# simply carried.
require(set(build['other_checks']) == {k for r, k, _, _ in summaries
                                       if r == 'other_checks'},
        'other_checks holds a number this script does not tie to a record')

# --- the M54 records the main results are derived from ---------------------
m54 = root/'data/m54'
for name in ['benchmark/method_comparison.csv', 'benchmark/cliff_comparison.csv',
             'benchmark/M54_benchmark_results.json', 'benchmark/TEST_LOCK.json',
             'transfer/M54_transfer_results.json', 'transfer/TEST_LOCK.json']:
    require((m54/name).is_file(), f'data/m54/{name} is missing')
if (m54/'benchmark/method_comparison.csv').is_file():
    rows = (m54/'benchmark/method_comparison.csv').read_text().splitlines()
    require(len(rows) == 59, f'{len(rows) - 1} benchmark tasks, expected 58')
for suite in ('benchmark', 'transfer'):
    lock = m54/suite/'TEST_LOCK.json'
    if lock.is_file():
        d = json.loads(lock.read_text())
        require(d.get('hyperparameters_selected_using_new_test_scores') is False,
                f'the {suite} lock does not record a clean selection')

# --- figures the paper includes --------------------------------------------
sources = [root/'paper.tex', *sorted((root/'sections').glob('*.tex'))]
included = set()
for tex in sources:
    included.update(m.group(1).strip() for m in re.finditer(
        r'\\includegraphics\s*(?:\[[^]]*\])?\{([^}]*)\}', tex.read_text()))
for figure in sorted(included):
    require((root/figure).is_file(), f'the paper includes {figure}, which is absent')
    require(figure in manifest['files'],
            f'the paper includes {figure}, which the manifest does not deliver')

# The ICML style files must be the official kit's, byte for byte. The digests
# were taken from the kit on the date the record names; this check needs no
# network, and the record says to re-download before submitting.
style = json.loads((root/'data/ICML2027_STYLE_DIGESTS.json').read_text())
require('data/ICML2027_STYLE_DIGESTS.json' in manifest['files'],
        'the style digest record is not delivered')
for name, want in sorted(style['files'].items()):
    here = root/name
    if require(here.is_file(), f'{name} is missing'):
        got = hashlib.sha256(here.read_bytes()).hexdigest()
        require(got == want,
                f'{name} differs from the official ICML 2027 kit')

# The readout-robustness appendix: the plan must predate it, the analysis must
# match the registered design, and neither may have touched a test row.
for name in ('data/M57_READOUT_PLAN.json', 'data/M57_readout_analysis.json'):
    require(name in manifest['files'], f'{name} is not delivered')
m57_plan = json.loads((root/'data/M57_READOUT_PLAN.json').read_text())
require(bool(m57_plan.get('written_before')),
        'the readout plan does not record when it was written')
require(len(m57_plan.get('prediction_under_test', {})) == 3,
        'the readout plan no longer registers three predictions')
m57 = json.loads((root/'data/M57_readout_analysis.json').read_text())
require(m57.get('test_features_indexed') is False,
        'the readout analysis does not record that it indexed no test features')
require(m57['cells'] == 40 and m57['tasks'] == 58 and len(m57['arms']) == 8,
        'the readout analysis does not match the registered design')
require(m57['reference_readout_tabpfn'].get('available') is True,
        'the readout analysis has no TabPFN side to compare against')
m57_rows = [l for l in (root/'tables/m57_readout.tex').read_text().splitlines()
            if l.endswith(r'\\') and '&' in l and 'Arm &' not in l]
require(len(m57_rows) == 8,
        f'{len(m57_rows)} rows in the readout table, expected 8')

# The task-resampling appendix: the plan must predate the record, the record
# must match the design the appendix describes, and both must ship.
for name in ('data/TASK_VARIATION_PLAN.json', 'data/TASK_VARIATION.json'):
    require(name in manifest['files'], f'{name} is not delivered')
plan = json.loads((root/'data/TASK_VARIATION_PLAN.json').read_text())
require(plan.get('written_before_any_computation') is True,
        'the task-variation plan does not claim to predate the computation')
require(len(plan.get('predictions', {})) == 4,
        'the task-variation plan no longer registers four predictions')
tv = json.loads((root/'data/TASK_VARIATION.json').read_text())
require(tv['tasks'] == 58 and tv['resampling']['B'] == 10000
        and tv['resampling']['seed'] == 2601,
        'the task-variation record does not match the registered design')
require(tv['cross_checks']['largest_disagreement_with_shipped_records'] < 1e-12,
        'the task-variation analysis disagrees with the shipped per-task means')
require(sum(tv['two_level_is_narrower_than_task_only'].values()) == 0,
        'a two-level interval is narrower than its tasks-only interval')
rows = [l for l in (root/'tables/task_variation.tex').read_text().splitlines()
        if l.endswith(r'\\') and '$-$' in l]
require(len(rows) == 7, f'{len(rows)} rows in the task-variation table, expected 7')

# The README tells a reader that requirements-analysis.txt is all the verifiers
# need.  Read the imports back out of the delivered scripts rather than trusting
# the list: a new import in a script is exactly how that sentence goes stale.
import ast as _ast
import sys as _sys
_req = (root / 'requirements-analysis.txt')
if require(_req.is_file(), 'requirements-analysis.txt is missing'):
    _named = {re.split(r'[<>=!~\[]', l.strip())[0].lower()
              for l in _req.read_text().splitlines()
              if l.strip() and not l.startswith('#')}
    _local = {f.stem for f in (root / 'scripts').glob('*.py')}
    _std = set(_sys.stdlib_module_names)
    _used = {}
    for _f in sorted((root / 'scripts').glob('*.py')):
        for _n in _ast.walk(_ast.parse(_f.read_text())):
            _mods = []
            if isinstance(_n, _ast.Import):
                _mods = [a.name.split('.')[0] for a in _n.names]
            elif isinstance(_n, _ast.ImportFrom) and _n.level == 0 and _n.module:
                _mods = [_n.module.split('.')[0]]
            for _m in _mods:
                if _m not in _std and _m not in _local:
                    _used.setdefault(_m.lower(), set()).add(_f.name)
    for _m in sorted(set(_used) - _named):
        require(False, f'scripts import {_m} ({sorted(_used[_m])[0]} and others) '
                       'but requirements-analysis.txt does not name it')
    for _m in sorted(_named - set(_used)):
        require(False, f'requirements-analysis.txt names {_m}, which no '
                       'delivered script imports')

if failures:
    print(json.dumps({'status': 'FAIL', 'failures': failures}, indent=2))
    raise SystemExit(1)
print(json.dumps({
    'status': 'PASS',
    'files_verified': len(manifest['files']),
    'pages': build['pdf_pages'],
    'main_text_last_page': build['main_text_last_page'],
    'figures_delivered': len(included),
    'author_record_delivered': build['author_record_delivered'],
    'attestations_not_re_verified_at_this_revision':
        build.get('attestations_not_re_verified_at_this_revision', []),
    'scope': 'Delivered bytes, page budget, fonts, local-path patterns and the '
             'expected evidence structure; not GPU replay, not a statistical '
             'coverage guarantee. scripts/replay_records.py re-derives the '
             'archived records themselves.'}, indent=2))
