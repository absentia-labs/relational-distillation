#!/usr/bin/env python3
"""Export existing locked M53 predictions and public labels; never fits a model."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def digest(x):
    return hashlib.sha256(x).hexdigest()


def parse_csv(raw, endpoints):
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    keys = [[r['Molecule Name'].strip(), r['SMILES'].strip()] for r in rows]
    y = np.array([[float(r[e]) if r[e].strip().lower() not in ('', 'nan', 'na', 'null')
                   else np.nan for e in endpoints] for r in rows], dtype=np.float64)
    assert len(keys) == len(set(k[0] for k in keys)) and not np.isinf(y).any()
    return keys, y


def npy_bytes(a):
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review-root', required=True, type=Path)
    p.add_argument('--test-csv', required=True, type=Path)
    p.add_argument('--train-csv', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--source-archive', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    root = a.review_root
    lock_raw = (root/'TEST_LOCK.json').read_bytes()
    lock = json.loads(lock_raw)
    if a.source_archive is not None:
        with ZipFile(a.source_archive) as archive:
            assert archive.read('TEST_LOCK.json') == lock_raw
            for name in archive.namelist():
                if name.startswith('predictions/') and name.endswith(('prediction.npy', 'COMPLETE.json', 'receipt.json')):
                    assert archive.read(name) == (root/name).read_bytes()
    prep_raw = (root/'prepared/COMPLETE.json').read_bytes()
    assert digest(prep_raw) == lock['prepared']
    prep = json.loads(prep_raw)
    inputs_raw = (root/'prepared/inputs.json').read_bytes()
    assert digest(inputs_raw) == prep['files']['inputs.json']
    inp = json.loads(inputs_raw)
    endpoints = [c['name'] for c in inp['contexts']]
    train_raw, test_raw = a.train_csv.read_bytes(), a.test_csv.read_bytes()
    for name, raw in [('expansion_data_train.csv', train_raw), ('expansion_data_test.csv', test_raw)]:
        assert digest(raw) == lock['data'][name] == prep['identity']['dataset'][name]
    test_keys, targets_full = parse_csv(test_raw, endpoints)
    train_keys, train_targets = parse_csv(train_raw, endpoints)
    assert test_keys == inp['test_keys'] and train_keys == inp['train_keys']
    positions = np.array(inp['primary_rows'], dtype=np.int64)
    strict = np.isin(positions, inp['strict_rows'])
    assert len(positions) == 2282 and strict.sum() == 1649
    scales = np.array([c['target_scale'] for c in inp['contexts']])
    for e, c in enumerate(inp['contexts']):
        y = train_targets[c['training_rows'], e]
        assert np.isfinite(y).all()
        np.testing.assert_allclose(np.mean(np.abs(y-np.median(y))), scales[e], rtol=1e-14, atol=0)
    seeds, arms = [42, 117, 709, 1701, 9001], ['F3', 'C', 'D', 'B']
    predictions = np.empty((4, 5, len(positions), 9), dtype=np.float64)
    proofs = {}
    for ai, arm in enumerate(arms):
        for si, seed in enumerate(seeds):
            for e in range(9):
                key = f's{seed}_{arm}/{e}'
                folder = root/'predictions'/key
                complete_raw = (folder/'COMPLETE.json').read_bytes()
                assert digest(complete_raw) == lock['predictions'][key]
                complete = json.loads(complete_raw)
                raw = (folder/'prediction.npy').read_bytes()
                assert digest(raw) == complete['files']['prediction.npy']
                vec = np.load(io.BytesIO(raw), allow_pickle=False)
                assert vec.shape == (len(positions),) and vec.dtype == np.dtype('float64') and np.isfinite(vec).all()
                # The exported numeric vector round-trips to the EXACT original .npy bytes.
                assert npy_bytes(vec) == raw
                receipt_raw = (folder/'receipt.json').read_bytes()
                assert digest(receipt_raw) == complete['files']['receipt.json']
                assert complete['identity']['prepared'] == lock['prepared']
                receipt = json.loads(receipt_raw)
                assert receipt['name'] == endpoints[e] and receipt['test_rows'] == len(positions)
                assert receipt['numeric_test_targets_read'] is False
                predictions[ai, si, :, e] = vec
                proofs[key] = {'complete_json_utf8': complete_raw.decode(),
                               'prediction_npy_sha256': digest(raw)}
    scaffolds = np.array(inp['test_scaffolds'])[positions]
    _, cluster_ids = np.unique(scaffolds, return_inverse=True)
    payload = dict(predictions=predictions, targets=targets_full[positions],
                   observed=np.isfinite(targets_full[positions]), strict_mask=strict,
                   scaffold_cluster_ids=cluster_ids, scaffold_strings=scaffolds,
                   row_positions_in_public_test_csv=positions,
                   molecule_names=np.array(test_keys)[:, 0][positions],
                   smiles=np.array(test_keys)[:, 1][positions],
                   arms=np.array(arms), split_seeds=np.array(seeds), endpoints=np.array(endpoints),
                   raw_training_context_scales=scales,
                   source_inputs_json_utf8=np.frombuffer(inputs_raw, dtype=np.uint8),
                   source_test_csv_utf8=np.frombuffer(test_raw, dtype=np.uint8),
                   source_train_csv_utf8=np.frombuffer(train_raw, dtype=np.uint8))
    outfile = a.output/'M53_prediction_evidence.npz'
    np.savez_compressed(outfile, **payload)
    provenance = {
        'schema': 'M53 locked prediction evidence v1',
        'scope': 'Public released labels and existing locked predictions; no GPU replay or new model fitting.',
        'npz_sha256': digest(outfile.read_bytes()),
        'test_lock_sha256': digest(lock_raw),
        'test_lock_json_utf8': lock_raw.decode(),
        'prepared_complete_json_utf8': prep_raw.decode(),
        'prediction_proofs': proofs,
        'array_axis_order': ['arm', 'split_seed', 'public_test_row_in_primary_order', 'endpoint'],
        'prediction_vectors_verified': len(proofs),
        'source_archive_sha256': digest(a.source_archive.read_bytes()) if a.source_archive else None,
        'row_alignment': 'Exact ordered (Molecule Name, SMILES) equality between pinned public CSV and locked inputs.json.',
        'bootstrap': {'draws': 2000, 'seed': 53001, 'cluster': 'Murcko scaffold; empty scaffold is one cluster'},
        'organizer_definition_sources': [
            'https://huggingface.co/spaces/openadmet/OpenADMET-ExpansionRx-Challenge/blob/main/utils.py',
            'https://huggingface.co/spaces/openadmet/OpenADMET-ExpansionRx-Challenge/blob/main/evaluate.py'],
        'organizer_definition_checked': '2026-11-18',
    }
    (a.output/'M53_prediction_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps({'npz_bytes': outfile.stat().st_size, 'sha256': provenance['npz_sha256'],
                      'vectors': len(proofs), 'primary_rows': len(positions), 'strict_rows': int(strict.sum())}, indent=2))


if __name__ == '__main__':
    main()
