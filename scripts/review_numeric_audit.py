#!/usr/bin/env python3
"""Direct CSV-label scoring independent of the packaged scoring utilities.
Requires NumPy. Does not fit models, change predictions, or select metrics.
"""
from pathlib import Path
import csv, io, json, numpy as np
import argparse
parser=argparse.ArgumentParser(description="Independently score the archived transfer predictions on both scales and cohorts.")
parser.add_argument('--crossed-replay',type=Path,help='Optional directory produced by analyze_m53_crossed_uncertainty.py --output DIR')
parser.add_argument('--output',type=Path,help='Optional JSON output; otherwise print the complete result')
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
z=dict(np.load(root/'data/M53_prediction_evidence.npz',allow_pickle=False))
records=list(csv.DictReader(io.StringIO(z['source_test_csv_utf8'].tobytes().decode('utf-8-sig'))))
y=np.array([[float(row[e]) if row[e].strip().lower() not in ('','na','nan','null') else np.nan for e in z['endpoints']] for row in records])[z['row_positions_in_public_test_csv']]
np.testing.assert_equal(y,z['targets'])
results={}
checks=0
for cohort,mask in [('primary',np.ones(len(y),bool)),('strict_scaffold_diagnostic',z['strict_mask'])]:
 for metric in ('raw_nMAE','organizer_scale_RAE'):
  all_scores=[]
  for ai,arm in enumerate(z['arms']):
   scores=[]
   for ri in range(5):
    es=[]
    for ti,e in enumerate(z['endpoints']):
     valid=mask & np.isfinite(y[:,ti]); truth=y[valid,ti]; pred=z['predictions'][ai,ri,valid,ti]
     if metric=='organizer_scale_RAE':
      if e!='LogD':
       truth=np.log10(1+np.maximum(truth,0)); pred=np.log10(1+np.maximum(pred,0))
      scale=np.abs(truth-truth.mean()).mean()
     else: scale=z['raw_training_context_scales'][ti]
     es.append(float(np.abs(pred-truth).mean()/scale)); checks+=1
    scores.append(es)
   all_scores.append(scores)
  scores=np.array(all_scores)
  results[metric+'__'+cohort]={str(a):float(scores[ai].mean()) for ai,a in enumerate(z['arms'])}
archived=json.loads((root/'data/m53_crossed/M53_crossed_uncertainty.json').read_text())
max_error=0
for key,values in results.items():
 for a,v in values.items():
  err=abs(v-archived['analyses'][key]['macro_scores'][a]); max_error=max(max_error,err)
  assert err<1e-12,(key,a,err)
replay_error=None
replay_arrays=0
if args.crossed_replay is not None:
 original=dict(np.load(root/'data/m53_crossed/M53_crossed_draws.npz',allow_pickle=False))
 replayed=dict(np.load(args.crossed_replay/'M53_crossed_draws.npz',allow_pickle=False))
 assert set(original)==set(replayed)
 replay_error=max(float(np.max(np.abs(original[k]-replayed[k]))) for k in original)
 replay_arrays=len(original)
 assert replay_error<1e-12
out={'status':'PASS','direct_endpoint_repetition_scores':checks,'macro_scores_checked':16,'macro_max_abs_error':max_error,'bootstrap_arrays_replayed':replay_arrays,'bootstrap_draws_per_array':10000 if replay_arrays else None,'bootstrap_max_abs_error':replay_error,'scores':results,'scope':'Independent direct scoring of archived vectors and public CSV labels; replay of supplied resampling code. No neural training, original inference, or M52 raw-label evaluation.'}
if args.output is not None:
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
