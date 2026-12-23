# Evaluating MedGraph-JEPA

Run these commands from the repository root after training all five overall
survival (OS) folds. Each command uses one process. The attribution step only
needs pandas and the five fold-level score tables.

## Inputs and interpretation

Set `CONFIG` to the exact training YAML for one run. Use a separate evaluation
directory for each model and cohort. The examples assume a local STAD config
and one visible GPU with bfloat16 support.

```bash
CONFIG=configs/STAD_full.yaml
CANCER=STAD
OUT=outputs/evaluation/full
DEVICE=cuda:0
```

- The config must point to the original OS CSV, features, local graphs, mutation
  graph metadata, text encoder and external gene evidence. If training used a
  knowledge override, set `external_knowledge_path` to that same file.
- Each directory `<output_path>/<run_name>/fold_{0..4}/` must contain
  `train.csv`, `val.csv` and `prognosis-best.pth.tar`. Keep the original seed
  and split settings. The scripts match the saved sample IDs against the
  reconstructed splits. The example reads `outputs/training/STAD_full/fold_0/`
  through `fold_4/`. The first 12 characters of a TCGA sample ID identify a patient.
- The OS CSV needs unique `sample_id`, nonnegative `survival_time` and binary
  `survival_event` (1 for death). Higher model scores indicate higher risk.
  For concordance, the scripts pass negative risk to lifelines.
- The training code selects the checkpoint using the same validation fold
  evaluated here. Treat results as internal validation estimates. For a separate
  test estimate, select epochs on an inner validation split and evaluate on
  untouched patients.
- Load only trusted checkpoints and tensor files. **Keep outputs private.**
  CSVs, JSON files and staging directories can contain sample IDs, survival
  outcomes, subtype labels, risks and local paths. Review aggregates separately
  before sharing.

## Kaplan–Meier analysis

```bash
KM=scripts/evaluate_v8_3_km_os.py
python "$KM" --config "$CONFIG" --cancer "$CANCER" --output-root "$OUT/km" --mode audit
for fold in 0 1 2 3 4; do
  python "$KM" --config "$CONFIG" --cancer "$CANCER" --output-root "$OUT/km" \
    --mode fold --fold "$fold" --device "$DEVICE" --batch-size 1 || break
done
python "$KM" --config "$CONFIG" --cancer "$CANCER" --output-root "$OUT/km" --mode aggregate
```

The audit checks folds, labels and checkpoint presence. Each fold assigns
validation patients above its training-risk median to the high-risk group.
Ties go to the low-risk group. The aggregate step pools group assignments,
plots survival in the source time units and reports the log-rank test, plus a
positive-follow-up sensitivity analysis when feasible. Find `km_os.png`,
`km_os.svg`, `oof_risk_groups.csv` and `summary.json` under
`$OUT/km/$CANCER/<run_name>/`. Intermediate scores live under `$OUT/km/staging/`.

## Frozen subtype probe

Supply a CSV with columns `cancer,patient_id,subtype` or the original
`pan.samplesID,cancer.type,Subtype_Selected` columns. Use `GBMLGG` in a
normalized CSV for the pooled GBM/LGG cohort. The probe excludes missing or
conflicting subtype labels and patients with multiple samples. Every subtype
must occur in the training portion of each fold.

```bash
PROBE=scripts/evaluate_v8_3_subtypes.py
LABELS=data/subtypes.csv
python "$PROBE" --config "$CONFIG" --cancer "$CANCER" --labels "$LABELS" \
  --output-root "$OUT/probe" --audit-only
python "$PROBE" --config "$CONFIG" --cancer "$CANCER" --labels "$LABELS" \
  --output-root "$OUT/probe" --device "$DEVICE" --batch-size 2
```

The encoder stays frozen. Each fold fits a standard scaler and a class-balanced
logistic classifier on its labeled training embeddings. `summary.json` reports
pooled out-of-fold and individual fold metrics including macro one-vs-rest
AUROC, macro average precision (AUPRC), macro F1 and balanced accuracy.
Undefined macro AUCs appear as null. The adjacent `excluded.csv` and
`oof_predictions.csv` files contain individual records. Results are under
`$OUT/probe/$CANCER/<run_name>/`.

## Fixed subsets and random missingness

```bash
MASK=scripts/evaluate_v8_3_missing_modalities.py
for fold in 0 1 2 3 4; do
  python "$MASK" --config "$CONFIG" --cancer "$CANCER" --output-root "$OUT/missing" \
    --fold "$fold" --device "$DEVICE" --batch-size 2 || break
done
python "$MASK" --config "$CONFIG" --cancer "$CANCER" --output-root "$OUT/missing" --summary
```

The evaluation first identifies complete cases from the underlying modalities
before applying the model's ablations. Each validation fold needs at least ten
complete cases. Patients with naturally missing inputs are audited separately.
The 15 fixed patterns name the **available** modalities. P denotes pathology,
R transcriptome, M mutation and C clinical text. For example, PR keeps pathology
and transcriptome. A branch disabled by the model remains disabled under every
mask, so P alone gives no active modality for a model trained without pathology.
Check that the eligible patients match before comparing different runs.

The two random protocols each use 20 draws per nominal drop probability
(0%, 10%, **20%**, 30%, **40%**, 50%, 70%, 90%). `anchor_wsi` keeps P and
samples the other three independently. `symmetric` samples all four and redraws
empty sets. The curve uses nominal probabilities. The CSV also gives the
realized missing fraction across all four inputs, which can be smaller.

Under `$OUT/missing/$CANCER/`, each `fold_<i>.csv` stores scores, with
separate patient-risk and audit files. The summary step checks all five folds,
writes `summary.csv` and `summary.json`, and draws `fixed_15_heatmap.png` and
`missing_rate_os.png`. `delta_from_full` is PRMC C-index minus masked C-index.
The mean weights folds equally. The 95% intervals use 2,000 bootstrap draws
over folds and mask repetitions within folds. They exclude patient resampling
and variability from retraining.

## Exact Shapley attribution

```bash
python scripts/modality_attribution.py --input-dir "$OUT/missing/$CANCER" \
  --output-dir "$OUT/attribution/$CANCER"
```

The command reads the 15 unique `fixed` scores in each `fold_<i>.csv`. Each
fold uses C-index as the subset utility, with the empty set fixed at 0.5.
A signed Shapley value averages a modality's marginal gain over all 24
insertion orders. Its absolute share divides the magnitude by the sum of the
four magnitudes **within that fold**. Shares are then averaged across folds.

- `per_fold_contribution.csv` includes signed values, absolute shares,
  full-minus-one masking deltas, the pathology share and the effective number
  of modalities, computed as the reciprocal sum of squared shares.
- `summary.csv` gives the number of defined folds, mean and between-fold
  sample standard deviation. If all signed contributions vanish, that fold's
  shares are undefined.
- `report.json` computes concentration as `1 − H(p)/ln(4)`, where `p` is the
  vector of mean shares and `H` is Shannon entropy using natural logs. A zero
  denotes equal shares. A one denotes concentration in one modality. The
  index is null if any fold lacks defined shares.

These measures describe how masking changes C-index for a fitted model.
They do not establish causal biological effects or superiority over another model.
