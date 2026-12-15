# Locked M53 prediction evidence and post-hoc metric sensitivity

This package lets readers recompute the original M53 raw-scale results and a clearly **post-hoc** sensitivity analysis from existing predictions. It contains no new model fitting, hyperparameter selection, prediction ensemble, or GPU training/inference replay.

## Recompute

From the manuscript source directory, with Python and NumPy installed:

```bash
python scripts/recompute_m53_sensitivity.py
python scripts/check_m53_metric_calculation.py
```

The first command verifies every source hash and all 180 prediction vectors, then writes endpoint CSVs and `data/m53_sensitivity/M53_metric_sensitivity.json`. Both primary (2,282 rows) and nested strict-scaffold (1,649 rows) populations are scored. It defaults to 2,000 joint scaffold bootstrap draws with seed 53001. The second command independently checks endpointwise calculations, agreement with the original six raw-score confidence intervals, and explicit duplicated-row resampling against the weighted implementation.

The export script is included for regenerating the compact evidence from the original review folder and pinned public train/test CSVs. It is not needed for normal recomputation:

```bash
python scripts/export_m53_evidence.py \
  --review-root /path/to/extracted_M53_review \
  --train-csv /path/to/expansion_data_train.csv \
  --test-csv /path/to/expansion_data_test.csv \
  --source-archive /path/to/M53_review_bundle.zip \
  --output data
```

## Contents and provenance

- `M53_prediction_evidence.npz` is 3,606,855 bytes. It includes float64 predictions with dimensions **arm × repetition × row × endpoint**, labels, missingness masks, strict-cohort mask, row identifiers, scaffold strings and integer clusters, endpoint names, original raw-metric context scales, and compressed original public CSV/prepared-input bytes. Read with `allow_pickle=False`.
- Arm order is **F3, C, D, B**; split-seed order is **42, 117, 709, 1701, 9001**. Predictions are independent fitted repetitions, not ensemble predictions.
- `M53_prediction_provenance.json` binds the NPZ to the original lock and completion manifests. Verification reconstructs the original `.npy` bytes from each array slice and checks all 180 SHA-256 hashes. It verifies ordered `(Molecule Name, SMILES)` agreement with the original locked input rows, public CSV hashes, context scales, and strict/scaffold metadata. The source review ZIP digest is included; all exported prediction files and their manifests were checked against that archive during export.
- The public train/test data were originally released as the ExpansionRx ML-ready files. The packed CSV bytes retain their original source hashes and allow checking label extraction and scale calculation without accessing a VM.
- These are consistency and reproducible-scoring checks against the archived lock, not an independent timestamp attestation or a rerun of models. Foundation-pretraining membership and model-training provenance limitations remain as described in the paper.

## Metrics: keep the primary and sensitivity distinct

**Original raw-scale nMAE:** for each endpoint and fitted repetition, divide raw-release-scale test MAE by the mean absolute deviation of observed training-context labels about their training median. Average the 45 endpoint/repetition scores equally. These original results are preserved in `M53_results.json`; the sensitivity script does not overwrite that file.

**Post-hoc organizer-scale RAE:** during manuscript revision, after viewing the original outcomes, we adopted the organizer's endpoint transform and RAE definition as a sensitivity. Transform **both** targets and predictions with `log10(1 + max(value, 0))`, except LogD, which is unchanged. Divide transformed MAE by the mean absolute deviation of transformed observed **test** labels about their **test mean**. Compute the denominator separately for each analysis population and average the 45 scores equally. No model or prediction was changed.

Definition sources, checked 2026-11-18:

- https://huggingface.co/spaces/openadmet/OpenADMET-ExpansionRx-Challenge/blob/main/utils.py (`clip_and_log_transform`, `metrics_per_ep`)
- https://huggingface.co/spaces/openadmet/OpenADMET-ExpansionRx-Challenge/blob/main/evaluate.py (`calculate_metrics`)

**This is not an official leaderboard replication.** The organizer's published code summarizes 1,000 endpointwise row-bootstrap samples. Here the point estimate is the plug-in RAE, and the five fitted repetitions and nine endpoints are averaged within the study. For uncertainty we resample common scaffold clusters jointly across endpoints/arms, keep the fitted models fixed, and recompute the transformed-test mean and denominator within each bootstrap draw. Conditional percentile intervals exclude model-refitting/seed-distribution uncertainty. Empty-scaffold rows form one cluster; the primary and strict cohorts contain 875 and 759 clusters respectively.

## Results and interpretation

| Population | F3 RAE | C RAE | D RAE | B RAE |
|---|---:|---:|---:|---:|
| Primary | 0.735233 | 0.729916 | **0.723493** | 0.742011 |
| Strict scaffold | 0.829452 | 0.820262 | **0.814610** | 0.836077 |

Lower is better. C improves over F3 by 0.723% on the primary population and 1.108% on the strict population; all five paired seed gains are positive. The primary absolute gain is 0.005317 with conditional 95% interval [0.001880, 0.009007].

D is better than C on this scoring scale: primary signed gain for C versus D is −0.006422, interval [−0.009598, −0.003012]; strict gain is −0.005652, interval [−0.010158, −0.000881]. This reverses the very small, inconclusive ordering under the original raw-scale metric. It strengthens the conclusion that a specific benefit from structural donor assignment over same-molecule teacher guidance is **not established**. The original primary analysis remains unchanged.

The JSON includes all contrasts, endpoint means/standard deviations, seed-level gains, relative reductions, support counts, and conditional intervals. The CSV files give full endpoint results for both populations and both metrics. `M53_sensitivity_verification.json` records the independent checks.
