# Eight survival methods on MedGraph-jepa folds

Use [compare.py](compare.py) from the repository root. These are **project adaptations** for the existing TCGA data pipeline. They use the same outer folds and C-index direction. Their architectures, inputs, losses and training schedules differ from the cited releases. No published C-indices or predictions are bundled. Each score comes from a new evaluation.

## Methods and implementation choices

| CLI name | Implementation and source | Scope of this adaptation |
| --- | --- | --- |
| `must` | [MUST](must.py) · [paper](https://arxiv.org/abs/2603.26071) · [project](https://github.com/KyleKWKim/MUST) | Four-way low-rank decomposition and conditional diffusion. Joint fitting with detached targets, one fixed noise draw per modality and ten DDIM steps. |
| `ps3` | [PS³](ps3.py) · [paper](https://arxiv.org/abs/2509.20022) · [project](https://github.com/manahilr/PS3) | Slide mixture statistics, pathway prototypes and clinical TF-IDF slots in joint attention. Adds a mutation block. The text slots cannot recover the original pathology report sections. |
| `ld_cvae` | [LD-CVAE](ld_cvae.py) · [paper](https://arxiv.org/abs/2503.09496) · [project](https://github.com/JJ-ZHOU-Code/RobustMultiModel) | Pathology information bottleneck, Gaussian product of experts and three differentiated decoders for RNA, mutation and clinical inputs. Uses posterior means at evaluation. |
| `survagent` | [SurvAgent](survagent.py) · [paper](https://arxiv.org/html/2511.16635v1) | A local report and case retrieval pipeline with three trained risk experts and a two-level interval search. Requires additional inputs described below. |
| `ccl` | [CCL](ccl.py) · [paper](https://arxiv.org/abs/2404.02394) · [project](https://github.com/moothes/CCL-survival) | Cohort-individual cooperative learning with private, shared and synergistic views. Uses soft slide clusters and censor-aware contrast within the inner training batch. |
| `mcat` | [MCATAdapted in models.py](models.py) · [project](https://github.com/mahmoodlab/MCAT) | Reuses the existing MedGraph-jepa co-attention implementation with RNA, mutation and clinical query tokens, plus a slide-only fallback. |
| `survpath` | [SurvPath](survpath.py) · [paper](https://arxiv.org/abs/2304.06819) · [project](https://github.com/mahmoodlab/SurvPath) | Bidirectional pathway and slide attention omits slide-to-slide attention. Uses prepared pathway scores and includes mutation and clinical tokens. |
| `dispro` | [DisPro](dispro.py) · [paper](https://arxiv.org/abs/2503.01653) · [project](https://github.com/Innse/DisPro) | UniPro prompt pretraining, frozen class vectors, multimodal instance selection and supervision of missing slots. Supply local BioBERT with `--biobert`. The default lightweight soft-prompt Transformer is a separate variant. |

## Inputs and execution

Install [the dependencies](../requirements.txt) and follow [the input guide](../DATA.md). Select a full configuration with nine pooled pathology inputs (one global and eight local), 643 global RNA coordinates followed by pathway scores, a flattened gene panel and tokenized clinical text. The loader constructs the pathology tokens from the global embedding and patch matrix. It fits clinical TF-IDF and per-feature scaling on the inner training set. All seven neural models use a scalar Cox risk head.

The default run evaluates the modalities naturally available in the held-out fold, with no additional test-time masking. The input files and graph metadata are required even for patients with missing inputs. A trained V8.3 model is unnecessary. For an exact comparison to an existing run, supply `--saved-splits` pointing to its folder containing all five pairs of train.csv and val.csv files. The comparison checks membership against the reconstructed folds and rejects patient overlap. If graph metadata lacks training sample IDs, verify the panel provenance separately.

Example for one fold and one method, with no GPU required by default:

```bash
python -m baselines.compare --model must --cancer STAD --fold 0
```

Use `--fold all` for five sequential folds, or specify `0` through `4` individually. Each invocation handles one method and one cohort. Valid cohort names are STAD, BLCA, BRCA, GBMLGG, LUAD, UCEC and KIRP. Custom YAML paths are relative to the working directory. Each output CSV is created exclusively. For repeated experiments choose a fresh `--output-root`.

```bash
python -m baselines.compare --model dispro --cancer STAD --fold all \
  --config configs/STAD_full.yaml --biobert models/biobert \
  --prompt-epochs 10 --device cuda:0
```

Fitting uses a patient-grouped 20% inner validation partition for early stopping, never the outer evaluation score. The full inner batch defines the Cox risk sets with Breslow ties. The default AdamW learning rate is 0.001, with at most 150 epochs and patience 20. The default training drop probability is 0.05 for R/M/C and 0.06 for P. To disable this augmentation set `--drop-rate 0`. The outer graph panels were selected before the inner split, so the inner validation loss is for model selection only. These choices differ from historical V8.3 checkpoint selection. Compare protocols explicitly when reporting results.

For the [saved missing-modality protocol](../EVALUATION.md) use a separate output root. The runner reads the audit and patient-mask columns only, checks complete-case membership and computes its own predictions. The 15 fixed patterns and repeated random masks refer to **available** modalities. Performance under artificial masks is an extension for methods that assume complete inputs.

```bash
python -m baselines.compare --model survpath --cancer STAD --fold all \
  --mask-dir outputs/evaluation/full/missing/STAD \
  --output-root outputs/comparison_masks --device cuda:0
```

## SurvAgent inputs

SurvAgent uses a separate inference procedure. It needs a local instruction-tuned text model with a chat template, safetensors weights, a compatible tokenizer and enough context for each prompt. Use a model that can answer numeric requests with digits only. Model loading uses local files. The adapter makes no external inference calls.

Supply a private directory containing `fold_0.jsonl` through `fold_4.jsonl` with one record for each training and evaluation sample. Each line has exactly two fields. The following illustrates the schema with placeholders.

```json
{"sample_id":"SAMPLE_KEY","reports":{"P":"Pathology summary","R":"RNA summary","M":"Mutation summary","C":"Baseline clinical summary"}}
```

Use sample keys from the cohort CSV. Supply an independent baseline report for every available modality. Exclude identifiers from the text, and screen out follow-up outcomes, survival labels and information from other modalities before use. Keep these files under the ignored `data/` directory. The code cannot verify the provenance of free text.

[agent_reports.py](agent_reports.py) also accepts structured pre-extracted slide observations, grouped RNA measurements, binary mutation panels and clinical text. It filters similar tiles, includes finer observations for low-confidence regions, and condenses each supplied modality separately. Raw slides, report extraction models, expert annotations and a gene knowledge service are outside the package. An embedding dictionary alone cannot reconstruct the reports.

```bash
python -m baselines.compare --model survagent --cancer STAD --fold 0 \
  --agent-cases data/agent/STAD --agent-model models/local-instruct \
  --time-unit days --device cuda:0
```

Set the time unit to match the original CSV (`days`, `months` or `years`). This command **fits MCAT, CCL and SurvPath sequentially** as local experts before loading the language model. Their risk quartiles are calibrated per input pattern on training cases. At least four eligible references per requested pattern are required. Retrieval ranks training cases by modality-specific TF-IDF similarity, using up to three neighbors with reviewed evidence notes and censoring status. The local agent picks one of four intervals using month boundaries 12, 24 and 36, then predicts a month within the interval. Negative predicted months give the final risk. Invalid numeric answers stop evaluation. No external patient reports are inferred from missing modalities.

## Five-fold results

Each run writes aggregate rows under `outputs/comparison/<method>/<cancer>/fold_<i>.csv`. Use [summarize.py](summarize.py) after obtaining all five folds for the requested methods.

```bash
python -m baselines.summarize --root outputs/comparison --cancer STAD \
  --models must ps3 ld_cvae survagent ccl mcat survpath dispro \
  --output outputs/STAD_summary.csv
```

Select fewer methods by listing only their names. The summary checks fold membership and mask fingerprints, protocols, seed, event counts, model variant and repeat IDs. It averages repeats within a fold before computing the unweighted mean and sample standard deviation of five fold values. The SD measures fold variability. It is not a confidence interval.
