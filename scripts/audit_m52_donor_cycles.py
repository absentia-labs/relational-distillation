#!/usr/bin/env python3
"""Audit saved C/S donor permutations against their original preparation receipts."""
from collections import Counter
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
evidence = root/'data/M52_donor_permutations.npz'
provenance = json.loads((root/'data/M52_donor_provenance.json').read_text())
assert hashlib.sha256(evidence.read_bytes()).hexdigest() == provenance['npz_sha256']
arrays = np.load(evidence, allow_pickle=False)
out = {'status': 'PASS', 'scope': 'Saved permutations and receipt digest consistency; not independent reconstruction of fingerprint similarity or molecular boundaries.',
       'source_archive_sha256': provenance['archive_sha256'], 'records': []}
for seed, record in provenance['records'].items():
    complete = json.loads(record['complete_json_utf8'])
    receipt = json.loads(record['receipt_json_utf8'])
    assert hashlib.sha256(record['receipt_json_utf8'].encode()).hexdigest() == complete['files']['receipt.json']
    for arm in ['C', 'S']:
        a = arrays[f'{arm}_{seed}']
        buf = io.BytesIO()
        np.save(buf, a, allow_pickle=False)
        assert hashlib.sha256(buf.getvalue()).hexdigest() == complete['files'][arm+'_donors.npy']
        n = len(a)
        np.testing.assert_array_equal(np.sort(a), np.arange(n))
        assert n == receipt['fit_states'] and not np.any(a == np.arange(n))
        visited, lengths = np.zeros(n, bool), []
        for start in range(n):
            if visited[start]:
                continue
            j, length = start, 0
            while not visited[j]:
                visited[j] = True
                j = int(a[j]); length += 1
            assert j == start
            lengths.append(length)
        if arm == 'S':
            assert lengths == [n], 'S is not a single cycle'
        hist = dict(sorted(Counter(lengths).items()))
        out['records'].append({'seed': int(seed), 'arm': arm, 'states': n,
                               'cycles': len(lengths), 'cycle_length_histogram': hist,
                               'states_in_reciprocal_pairs': 2*hist.get(2, 0),
                               'reciprocal_state_fraction': 2*hist.get(2, 0)/n,
                               'mean_Tanimoto_from_receipt': receipt['assignments'][arm]['mean_Tanimoto']})
out_dir = Path(sys.argv[sys.argv.index('--output')+1]) if '--output' in sys.argv \
    else root/'work'
# Writes to work/ by default. The archived record under data/ is
# pinned by MANIFEST_SHA256.json, and re-derived floating-point error
# magnitudes differ in their last bits between library versions, so
# overwriting it would break the delivered digests for no reason.
# scripts/replay_records.py runs this and compares the two.
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir/'M52_DONOR_CYCLE_AUDIT.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
