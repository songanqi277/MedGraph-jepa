"""Compute Reactome pathway scores and fold-specific pathway graphs."""
import logging
from pathlib import Path

import gseapy as gp
import numpy as np
import pandas as pd
import torch

LOG = logging.getLogger(__name__)
SEED = 43
NUM_PATHWAYS = 128
MIN_SHARED_RNA_GENES = 30
MAX_SHARED_RNA_GENES = 300
MIN_PATHWAY_STD = 0.01
TOP_K_NEIGHBORS = 8
MIN_JACCARD = 0.02

def sample_id_from_column(column: str) -> str:
    return str(column)[:15]


def load_rna(cohort: pd.DataFrame, raw_root: Path, gene_info_path: Path) -> pd.DataFrame:
    gene_info = pd.read_csv(gene_info_path, usecols=["ensg_id", "gene_symbol"])
    gene_info["ensg_id"] = gene_info.ensg_id.astype(str).str.split(".").str[0]
    gene_info["gene_symbol"] = gene_info.gene_symbol.astype(str).str.upper()
    mapping = dict(zip(gene_info.ensg_id, gene_info.gene_symbol))
    matrices = []
    for cancer, subset in cohort.groupby("cancer_type", sort=True):
        path = raw_root / f"TCGA-{cancer}.star_tpm.tsv.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        header = pd.read_csv(path, sep="\t", compression="gzip", nrows=0).columns.tolist()
        ensembl_col = header[0]
        wanted = set(subset.sample_id)
        selected = {}
        for column in header[1:]:
            patient = sample_id_from_column(column)
            if patient in wanted and patient not in selected.values():
                selected[column] = patient
        found = set(selected.values())
        if found != wanted:
            raise RuntimeError(f"{cancer}: {len(wanted - found)} cohort patients lack raw RNA")
        raw = pd.read_csv(
            path, sep="\t", compression="gzip",
            usecols=[ensembl_col, *selected],
            dtype={column: np.float32 for column in selected},
        )
        raw[ensembl_col] = raw[ensembl_col].astype(str).str.split(".").str[0]
        raw = raw.rename(columns=selected).groupby(ensembl_col, as_index=True).mean(numeric_only=True)
        raw["gene_symbol"] = [mapping.get(ensembl) for ensembl in raw.index]
        raw = raw.dropna(subset=["gene_symbol"])
        raw = raw[raw.gene_symbol != "NAN"]
        expression = raw.set_index("gene_symbol").groupby(level=0).mean(numeric_only=True)
        matrices.append(expression)
        LOG.info("%s: genes=%d patients=%d", cancer, len(expression), expression.shape[1])
    combined = pd.concat(matrices, axis=1, join="outer").fillna(0.0).astype(np.float32)
    if combined.columns.duplicated().any():
        raise RuntimeError("Duplicate patient columns across cancer RNA files")
    combined = combined.reindex(columns=cohort.sample_id.tolist())
    if combined.isna().any().any() or not np.isfinite(combined.to_numpy()).all():
        raise RuntimeError("Missing or non-finite RNA expression values")
    LOG.info("Combined RNA: %d genes x %d patients", *combined.shape)
    return combined


def load_reactome_gmt(gmt_path: Path):
    pathways = {}
    with open(gmt_path, "r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            name = fields[0]
            genes = sorted({gene.upper() for gene in fields[2:] if gene.strip()})
            pathways[name] = genes
    logging.info("Reactome pathways in GMT: %d", len(pathways))
    return pathways


def make_candidate_pathways(all_pathways, available_genes):
    available_genes = set(available_genes)
    candidates, coverage = {}, {}
    for name, genes in all_pathways.items():
        shared = sorted(set(genes) & available_genes)
        if MIN_SHARED_RNA_GENES <= len(shared) <= MAX_SHARED_RNA_GENES:
            candidates[name] = shared
            coverage[name] = len(shared)

    candidates = {name: candidates[name] for name in sorted(candidates)}
    coverage = {name: coverage[name] for name in candidates}
    logging.info(
        "Candidate pathways after %d <= RNA-overlap <= %d: %d",
        MIN_SHARED_RNA_GENES,
        MAX_SHARED_RNA_GENES,
        len(candidates),
    )
    if len(candidates) < NUM_PATHWAYS:
        raise RuntimeError("Fewer than 128 candidate pathways remain.")
    return candidates, coverage


def compute_ssgsea(expression, candidate_pathways):
    names = list(candidate_pathways)
    logging.info("Running ssGSEA for %d candidate pathways ...", len(names))
    result = gp.ssgsea(
        data=expression,
        gene_sets=candidate_pathways,
        outdir=None,
        sample_norm_method="rank",
        min_size=8,
        max_size=2000,
        permutation_num=0,
        no_plot=True,
        threads=4,
        seed=SEED,
        verbose=False,
    )
    score_df = result.res2d.pivot(index="Name", columns="Term", values="NES")
    score_df.index = score_df.index.astype(str)
    score_df = score_df.reindex(index=expression.columns.astype(str), columns=names)
    score_df = score_df.astype(np.float32)
    if score_df.isna().any().any() or not np.isfinite(score_df.to_numpy()).all():
        raise RuntimeError("ssGSEA produced NaN or Inf scores.")
    return score_df


def select_fold_pathways(scores_all, train_patient_ids, candidate_coverage):
    train_scores = scores_all.loc[train_patient_ids]
    train_std = train_scores.std(axis=0, ddof=1)
    eligible = [name for name in scores_all.columns if train_std[name] >= MIN_PATHWAY_STD]
    if len(eligible) < NUM_PATHWAYS:
        raise RuntimeError(
            f"Only {len(eligible)} pathways satisfy std >= {MIN_PATHWAY_STD}; "
            "lower MIN_PATHWAY_STD."
        )
    selected = sorted(eligible, key=lambda name: (-float(train_std[name]), name))[:NUM_PATHWAYS]
    selected_pathways = {name: None for name in selected}
    selected_std = {name: float(train_std[name]) for name in selected}
    selected_coverage = {name: int(candidate_coverage[name]) for name in selected}
    return selected, selected_pathways, selected_std, selected_coverage


def build_pathway_edges(selected_names, candidate_pathways):
    gene_sets = [set(candidate_pathways[name]) for name in selected_names]
    undirected = set()
    for i, current in enumerate(gene_sets):
        candidates = []
        for j, neighbor in enumerate(gene_sets):
            if i == j:
                continue
            union = len(current | neighbor)
            similarity = len(current & neighbor) / union if union else 0.0
            if similarity >= MIN_JACCARD:
                candidates.append((similarity, j))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        for _, j in candidates[:TOP_K_NEIGHBORS]:
            undirected.add((min(i, j), max(i, j)))

    src, dst = list(range(len(selected_names))), list(range(len(selected_names)))
    for i, j in sorted(undirected):
        src.extend([i, j])
        dst.extend([j, i])
    return torch.tensor([src, dst], dtype=torch.long)



def build(cohort, raw_root: Path, gene_info: Path, gmt: Path, output_root: Path):
    """Select the pathways on each training partition and write all sample graphs."""
    expression = load_rna(cohort, raw_root, gene_info)
    pathways = load_reactome_gmt(gmt)
    candidates, coverage = make_candidate_pathways(pathways, expression.index)
    scores = compute_ssgsea(expression, candidates)
    all_ids = cohort.sample_id.tolist()
    if scores.index.tolist() != all_ids:
        raise RuntimeError("ssGSEA patient order mismatch")
    for fold in range(5):
        train_ids = cohort.loc[cohort.heldout_fold != fold, "sample_id"].tolist()
        heldout_ids = cohort.loc[cohort.heldout_fold == fold, "sample_id"].tolist()
        selected, _, train_std, selected_coverage = select_fold_pathways(scores, train_ids, coverage)
        edges = build_pathway_edges(selected, candidates)
        LOG.info("Fold %d: pathways=%d edges=%d", fold, len(selected), edges.shape[1])
        folder = output_root / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=False)
        torch.save(
            {
                "fold_idx": fold,
                "cohort_sample_ids": all_ids,
                "train_sample_ids": train_ids,
                "heldout_sample_ids": heldout_ids,
                "num_pathways": len(selected),
                "num_edges": int(edges.shape[1]),
                "pathway_names": selected,
                "pathway_std_train_only": train_std,
                "pathway_gene_coverage": selected_coverage,
                "edge_index": edges,
                "selection_method": "Reactome; 30-300 RNA-overlap genes; training-fold ssGSEA std >= 0.01; top-128 std",
                "edge_method": "top-8 Jaccard pathway-gene-set neighbors; self-loops",
            }, folder / "_graph_metadata.pt",
        )
        values = scores.loc[all_ids, selected].to_numpy(dtype=np.float32)
        for sample_id, row in zip(all_ids, values):
            torch.save(
                {"x": torch.from_numpy(row.copy()).unsqueeze(-1), "edge_index": edges,
                 "pathway_names": selected, "local_available": torch.tensor(True)},
                folder / f"{sample_id}.pt",
            )
        LOG.info("Fold %d: saved %d patient graphs", fold, len(all_ids))
    LOG.info("Done: %s", output_root)
