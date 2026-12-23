# MedGraph-jepa

MedGraph-jepa (V8.3) is a research implementation for overall survival prediction from **pathology, RNA expression, somatic mutations and clinical text**. The model represents each patient with a seven-node graph. One patient node connects to four modality representations and two local summaries derived from image patches and RNA pathways. The mutation encoder uses a gene interaction graph and frozen gene evidence.

Training has two stages. During alignment, the model predicts masked graph representations using an exponential moving average target network. The survival stage initializes from the aligned checkpoint for each fold and optimizes a Cox-based risk objective.

## Getting started

Use Python 3.10 or 3.11 and a CUDA build of PyTorch compatible with your GPU. The supplied model settings use bfloat16. The dependencies below are suggested for setup and are not an environment lockfile.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Before training, follow [Preparing inputs](DATA.md). The code expects a cohort CSV, sample-keyed feature dictionaries, local graphs, a frozen gene evidence file and locally available MedGemma weights. Obtain the data and models under their respective access terms. None of those artifacts are included here.

Run from the repository root. Edit the data and model paths in [the STAD configuration](configs/STAD_full.yaml) first.

```bash
export CUDA_VISIBLE_DEVICES=0
TRAIN=src/train_rgcn_v8_3_alphagenome_mechanism.py
CONFIG=configs/STAD_full.yaml
python "$TRAIN" --config "$CONFIG" --task align
python "$TRAIN" --config "$CONFIG" --task prognosis
```

Each stage runs five folds in sequence. Prognosis checks all five ALIGN checkpoints against the gene evidence before training. Outputs for this example go to `outputs/training/STAD_full/`. Each fold has its own split files and checkpoints. The stage summary is written to `<task>_cross_validation_results.csv`.

To resume an interrupted stage, repeat its command with the same configuration and output directory. The runner checks completed folds and reads the latest epoch checkpoint where available. Use `--start-fold 2` to start at the third fold only if the two earlier folds have saved best checkpoints. For a new experiment, change `run_name` to keep the checkpoints separate.

## Experiments

The [configuration directory](configs/) includes STAD, BRCA, BLCA, GBMLGG, KIRP, LUAD and UCEC. STAD uses the full run matched to the ablation series. The five additional cohorts beyond STAD and BRCA use a different fine-tuning recipe. Check batch sizes, modality dropout, trainable layers and split settings when making comparisons.

For STAD or BRCA, substitute the relevant YAML in **both** training commands.

| Configuration suffix | Change relative to the full model |
| --- | --- |
| `full` | Graph prediction, orthogonal factors and all four modalities |
| `no_jepa` | Sets the graph prediction loss weight to zero. Other alignment objectives remain active. |
| `no_orthogonal` | Disables the orthogonal predictive factor readout |
| `no_pathology` | Ablates the pathology branch |
| `no_transcriptome` | Ablates the RNA branch |
| `mutation_binary01` | Uses one binary mutation indicator per gene and a separate graph directory |

Branch ablations still require the input artifacts used to reconstruct the cohort. Keep patient groups and row order consistent across runs.

- [Evaluation](EVALUATION.md) covers survival curves, fixed and random missing modalities, four-modality Shapley attribution and frozen subtype probes.
- [Baselines](baselines/README.md) documents vector fusion, CNN, Transformer and four adapted comparison methods.
- [Source](src/) includes the V8.3 entry point and the earlier encoder and training modules it imports. Use the V8.3 entry point above for all supplied configurations.

The training runner uses validation-fold performance for checkpoint selection. Report those fold scores as internal validation. An independent performance estimate requires a separate held-out evaluation. These research scripts are not intended for clinical decisions.

## Acknowledgements

This work builds on [M3-JEPA](https://github.com/HongyangLL/M3-JEPA). See [NOTICE.md](NOTICE.md) for upstream attribution, modifications and the scope of this source distribution.
