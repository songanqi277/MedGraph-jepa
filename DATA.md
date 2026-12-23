# Preparing MedGraph-JEPA inputs

Run the commands from the repository root. All YAML paths are relative to that directory. If you already have the feature dictionaries and graphs, point the YAML entries at them and skip graph construction. Keep participant data, generated graphs, caches, licensed checkpoints and private manifests outside version control. Load only trusted PyTorch files because the loaders deserialize Python objects.

The training configurations cover seven cohorts. The optional RNA and mutation builders below target **STAD and BRCA**. Use precomputed matching graphs for BLCA, GBMLGG, KIRP, LUAD and UCEC. For GBMLGG the YAML expects a combined global RNA dictionary.

## Inputs for training

| Configuration field | Expected local artifact |
| --- | --- |
| `data.csv_path` | OS cohort CSV, one row per unique sample, with `sample_id`, nonnegative `survival_time` in consistent units and binary `survival_event` (1 for an observed event). Keep the same row order throughout preprocessing and training. |
| `data.path_pt_path` | Sample-keyed PyTorch dictionary of TITAN global slide embeddings. The example configurations use 768 dimensions. |
| `data.tran_pt_path` | Sample-keyed dictionary of BulkFormer RNA embeddings. The examples use 643 dimensions. |
| `data.text_pt_path` | Sample-keyed dictionary of tokenized clinical prompts. Each entry supplies `input_ids` and `attention_mask` with shape `[1, L]` and optionally `token_type_ids`. Use a matching tokenizer, pad to a common length, and exclude future outcomes. |
| `models.text_encoder_name` | Local MedGemma model files at `models/medgemma-1.5-4b-it` or the directory you configured. |
| `data.path_local_graph_dir` | One file per slide at `<sample_id>.pt`. Each contains patch embeddings `x` and spatial `edge_index`. |
| `data.tran_local_graph_dir` | Per-fold Reactome pathway graphs with one scalar per pathway. |
| `data.mutation_graph_root` | Per-fold STRING graphs. A full-model graph uses 128 genes and 20 features per gene. The binary ablation uses one feature per gene. |
| `external_knowledge_path` | Frozen gene evidence under `data/external_knowledge/`. Supply a PyTorch mapping with `schema` equal to `OS_JEPA_external_gene_evidence_v6_1`, integer `dimension` and `gene_vectors` mapping gene symbols to 1-D tensors of that width. The original CIViC/PubMed artifacts use 64 dimensions. At least one gene in every fold panel must have nonzero evidence. |

The cohort CSV, global embeddings, tokenized prompts, frozen external evidence and pretrained weights are externally prepared inputs. This release does not generate them. The trainer filters rows against the three global dictionaries and the mutation graph metadata. A missing global dictionary entry can remove a row before any modality masking experiment.

RNA and mutation graph directories contain `fold_0/` through `fold_4/`. Each fold has `_graph_metadata.pt` and `<sample_id>.pt` for the cohort. Per-sample graphs use an `x` tensor and a `[2, E]` integer `edge_index`. The loaders respect `local_available` for WSI/RNA and `available` for mutation. Keep graph dimensions consistent within each fold. Use one 15-character TCGA sample key across the CSV, dictionaries, filenames and raw assay tables. Patient grouping uses the first 12 characters.

RNA metadata must supply `fold_idx`, `num_pathways` and `edge_index`. Mutation metadata must supply `cohort_sample_ids`, `num_genes`, `node_feature_dim`, ordered `gene_names`, `feature_names` and `edge_index`. The trainer checks that the first feature is `log1p_mutation_count` for full graphs and `mutation_binary_01` for binary graphs.

## Optional graph construction

These commands adapt the original graph builders to read local inputs. They make no service requests. Run them only for missing graph sets, using fresh output directories for fold-specific graphs. Install the training dependencies first. RNA construction also uses `gseapy` and AVI cache reading requires a Parquet engine such as `pyarrow`.

The mutation and RNA builders intersect the CSV with the global dictionaries and the sample keys in `data/TCGA/TCGA_genome/TCGA-STAD.pt`. This last dictionary establishes cohort eligibility. The same intersection and ordering are used for both builders. With a `patient_heldout_fold` column in the CSV, use integer labels 0 through 4 and keep all samples from a patient in one fold. Otherwise both builders reproduce the trainer's event/time-quartile stratification with the YAML seed and stop if a patient spans folds. A column called only `heldout_fold` does not fix the trainer's split. Rebuild the graphs whenever eligibility, row order, labels or fold assignments change. Graphs built on a different endpoint may have different training partitions.

### Mutation graphs

Place the gzipped somatic mutation table at `data/TCGA/Org/TCGA-STAD.somaticmutation_wxs.tsv.gz`. The tab-separated columns are `sample`, `gene`, `effect`, `dna_vaf`, `chrom`, `start`, `ref`, `alt` and optionally `callers`. Provide STRING human `9606.protein.links.v12.5.txt.gz` and `9606.protein.info.v12.5.txt.gz` under `data/mutation_ppi/`.

```bash
python -m preprocessing.build_graphs --config configs/STAD_full.yaml --cancer STAD --stage mutation
python -m preprocessing.build_graphs --config configs/STAD_full.yaml --cancer STAD --stage avi \
  --cache data/TCGA/TCGA_mutation/STAD_avi.parquet
```

The first stage selects genes from the training partition of each fold with STRING minimum score 700. It writes eight features per gene to `data/TCGA/TCGA_mutation/STAD_ppi_base`. The second stage joins a **precomputed** AlphaGenome Atlas cache, adds four summary and eight mechanism features, and writes to `data.mutation_graph_root`. Use a cache from the same genome assembly with one row per `chrom, position, ref, alt` key, `status` equal to `ok`, `avi_score`, and all columns listed in [MECHANISM_SOURCES](preprocessing/avi.py). The cache must cover standard SNVs in the union of all fold panels. Chromosome names use the `chr` prefix.

### RNA graphs

Supply `data/TCGA/Org/TCGA-STAD.star_tpm.tsv.gz` with Ensembl identifiers in column one and sample IDs in the header. Put `bulkformer_gene_info.csv` (columns `ensg_id`, `gene_symbol`) and `reactome_human.gmt` under `data/pathway/`.

```bash
python -m preprocessing.build_graphs --config configs/STAD_full.yaml --cancer STAD --stage rna
```

Each fold retains 128 pathways ranked by training-set ssGSEA variability. Edges use Jaccard similarity of gene sets. The output follows `data.tran_local_graph_dir`.

### Pathology graphs

This optional stage requires a CUDA device, local UNI2-h weights, `timm`, `torchvision`, `Pillow`, `tqdm`, and the HoneyBee WSI implementation providing the imports in [build_wsi.py](preprocessing/build_wsi.py). The tab-separated slide manifest requires `patient_id` (the full sample key used by the loader), `selected_slide_id` and `source_svs_path` pointing to a complete local SVS file. Use one row per sample.

```bash
python -m preprocessing.build_wsi --manifest data/TCGA/TCGA_SVS/STAD_selected_svs_manifest.tsv \
  --checkpoint models/UNI2-h/pytorch_model.bin --out-dir data/TCGA/TCGA_SVS/STAD_patch_graph_v1
```

Defaults select up to 128 patches with 1,536 features and eight spatial neighbors per patch. The loader uses the first sorted slide graph as a shape template. Make sure it has the full patch count. Missing slides and eligible shorter graphs are masked. The extractor logs per-slide failures and skips existing files, so check coverage after extraction.

### Binary mutation ablation

Supply the binary vector dictionary and its ordered `TCGA-STAD_gene_list.txt` under `data/TCGA/TCGA_genome/`, with one unique gene per line. Build the full graphs first.

```bash
python -m preprocessing.build_binary --config configs/STAD_full.yaml \
  --binary-config configs/STAD_mutation_binary01.yaml --cancer STAD
```

This keeps the existing fold panels and edges and substitutes one binary indicator per gene. The output is the graph directory in the binary YAML.

For BRCA, use `configs/BRCA_full.yaml`, `configs/BRCA_mutation_binary01.yaml`, `--cancer BRCA` and matching BRCA inputs. The default cohort file is `data/v8_3_tcga_20261020/BRCA/cohort.csv`. The slide graph directory is shared at `data/TCGA/TCGA_SVS/ALL_patch_graph_v1`. Pass this directory as `--out-dir` for WSI extraction or point both YAML files at the same alternative directory.
