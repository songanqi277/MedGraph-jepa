"""Fold-specific STRING panels and eight mutation features per gene."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LOGGER = logging.getLogger("build_mutation_ppi_v8_1")


EFFECT_SCORE = {
    "transcript_ablation": 1.00,
    "splice_acceptor_variant": 0.95,
    "splice_donor_variant": 0.95,
    "stop_gained": 0.95,
    "frameshift_variant": 0.90,
    "stop_lost": 0.85,
    "start_lost": 0.85,
    "inframe_insertion": 0.70,
    "inframe_deletion": 0.70,
    "missense_variant": 0.60,
    "protein_altering_variant": 0.50,
    "splice_region_variant": 0.45,
    "synonymous_variant": 0.10,
}


def sample_id_from_raw(value: str) -> str:
    return str(value)[:15]


def effect_to_score(value: str) -> float:
    text = str(value).lower()

    scores = [
        score
        for effect_name, score in EFFECT_SCORE.items()
        if effect_name in text
    ]

    return max(scores) if scores else 0.30


def load_mutation_table(mutation_tsv: Path, valid_ids: set[str]) -> pd.DataFrame:
    df = pd.read_csv(
        mutation_tsv,
        sep="\t",
        compression="gzip",
        low_memory=False,
    )

    required = {
        "sample",
        "gene",
        "effect",
        "dna_vaf",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Mutation TSV lacks required columns: {sorted(missing)}"
        )

    df["sample_id"] = df["sample"].map(sample_id_from_raw)
    df["gene"] = df["gene"].astype(str).str.strip()
    df["effect_score"] = df["effect"].map(effect_to_score)

    df["dna_vaf"] = pd.to_numeric(
        df["dna_vaf"],
        errors="coerce",
    ).fillna(0.0)

    df["dna_vaf"] = df["dna_vaf"].clip(0.0, 1.0)

    effect_text = df["effect"].astype(str).str.lower()
    df["is_truncating"] = effect_text.str.contains(
        "transcript_ablation|splice_acceptor_variant|splice_donor_variant|stop_gained|frameshift_variant|start_lost|stop_lost",
        regex=True,
    ).astype(np.float32)
    df["is_missense_inframe"] = effect_text.str.contains(
        "missense_variant|protein_altering_variant|inframe_insertion|inframe_deletion",
        regex=True,
    ).astype(np.float32)
    df["is_splice"] = effect_text.str.contains(
        "splice_acceptor_variant|splice_donor_variant|splice_region_variant",
        regex=True,
    ).astype(np.float32)
    if "callers" in df.columns:
        df["caller_support"] = df["callers"].fillna("").astype(str).map(
            lambda value: min(
                len([item for item in value.replace(",", ";").split(";") if item]), 4
            ) / 4.0
        )
    else:
        df["caller_support"] = 0.0

    df = df[
        df["sample_id"].isin(valid_ids)
        & df["gene"].notna()
        & (df["gene"] != "")
        & (df["gene"] != "nan")
    ].copy()

    LOGGER.info(
        "Mutation records after cohort filter: %d",
        len(df),
    )

    LOGGER.info(
        "Patients with at least one called mutation: %d",
        df["sample_id"].nunique(),
    )

    return df


def load_string_ppi(
    links_path: Path,
    info_path: Path,
    min_score: int,
) -> pd.DataFrame:
    info = pd.read_csv(
        info_path,
        sep="\t",
        compression="gzip",
        low_memory=False,
    )

    protein_column = (
        "#string_protein_id"
        if "#string_protein_id" in info.columns
        else "string_protein_id"
    )

    if protein_column not in info.columns:
        raise ValueError(
            "Cannot find STRING protein identifier column."
        )

    if "preferred_name" not in info.columns:
        raise ValueError(
            "Cannot find STRING preferred_name column."
        )

    protein_to_gene = dict(
        zip(
            info[protein_column].astype(str),
            info["preferred_name"].astype(str),
        )
    )

    links = pd.read_csv(
        links_path,
        sep=r"\s+",
        compression="gzip",
        low_memory=False,
    )

    required = {"protein1", "protein2", "combined_score"}

    if not required.issubset(links.columns):
        raise ValueError(
            f"STRING links columns: {links.columns.tolist()}"
        )

    links = links[
        links["combined_score"] >= min_score
    ].copy()

    links["gene1"] = links["protein1"].map(protein_to_gene)
    links["gene2"] = links["protein2"].map(protein_to_gene)

    links = links[
        links["gene1"].notna()
        & links["gene2"].notna()
        & (links["gene1"] != links["gene2"])
    ][["gene1", "gene2", "combined_score"]].copy()

    links["gene1"] = links["gene1"].astype(str)
    links["gene2"] = links["gene2"].astype(str)

    LOGGER.info(
        "STRING high-confidence edges: %d",
        len(links),
    )

    return links


def aggregate_patient_gene_features(
    mutation_df: pd.DataFrame,
) -> pd.DataFrame:
    table = (
        mutation_df.groupby(["sample_id", "gene"])
        .agg(
            mutation_count=("gene", "size"),
            mean_vaf=("dna_vaf", "mean"),
            max_vaf=("dna_vaf", "max"),
            max_effect=("effect_score", "max"),
            truncating_fraction=("is_truncating", "mean"),
            missense_inframe_fraction=("is_missense_inframe", "mean"),
            splice_fraction=("is_splice", "mean"),
            mean_caller_support=("caller_support", "mean"),
        )
        .reset_index()
    )

    table["log_mutation_count"] = np.log1p(
        table["mutation_count"].astype(np.float32)
    )

    return table


def choose_fold_gene_panel(
    patient_gene: pd.DataFrame,
    train_ids: set[str],
    ppi: pd.DataFrame,
    num_genes: int,
) -> list[str]:
    train_data = patient_gene[
        patient_gene["sample_id"].isin(train_ids)
    ].copy()

    mutation_frequency = (
        train_data.groupby("gene")["sample_id"]
        .nunique()
        .sort_values(ascending=False)
    )

    ppi_genes = set(ppi["gene1"]) | set(ppi["gene2"])

    ranked = [
        gene
        for gene in mutation_frequency.index.tolist()
        if gene in ppi_genes
    ]

    if len(ranked) < num_genes:
        raise RuntimeError(
            f"Only {len(ranked)} train-fold mutation genes map to "
            f"STRING PPI; cannot build {num_genes}-gene panel."
        )

    return ranked[:num_genes]


def make_edge_index(
    panel_genes: list[str],
    ppi: pd.DataFrame,
) -> torch.Tensor:
    gene_to_index = {
        gene: index
        for index, gene in enumerate(panel_genes)
    }

    selected = ppi[
        ppi["gene1"].isin(gene_to_index)
        & ppi["gene2"].isin(gene_to_index)
    ]

    edges = set()

    for row in selected.itertuples(index=False):
        source = gene_to_index[row.gene1]
        target = gene_to_index[row.gene2]

        edges.add((source, target))
        edges.add((target, source))

    if not edges:
        raise RuntimeError(
            "No PPI edges remained in selected mutation gene panel."
        )

    edge_index = torch.tensor(
        sorted(edges),
        dtype=torch.long,
    ).t().contiguous()

    return edge_index


def patient_feature_tensor(
    sample_id: str,
    panel_genes: list[str],
    patient_gene: pd.DataFrame,
) -> torch.Tensor:
    num_genes = len(panel_genes)

    x = torch.zeros(
        num_genes,
        8,
        dtype=torch.float32,
    )

    rows = patient_gene[
        patient_gene["sample_id"] == sample_id
    ].set_index("gene")

    for index, gene in enumerate(panel_genes):
        if gene not in rows.index:
            continue

        value = rows.loc[gene]

        # Keep one feature vector per sample and gene.
        if isinstance(value, pd.DataFrame):
            value = value.iloc[0]

        x[index, 0] = float(value["log_mutation_count"])
        x[index, 1] = float(value["mean_vaf"])
        x[index, 2] = float(value["max_vaf"])
        x[index, 3] = float(value["max_effect"])
        x[index, 4] = float(value["truncating_fraction"])
        x[index, 5] = float(value["missense_inframe_fraction"])
        x[index, 6] = float(value["splice_fraction"])
        x[index, 7] = float(value["mean_caller_support"])

    return x



FEATURE_NAMES = [
    "log1p_mutation_count", "mean_dna_vaf", "max_dna_vaf", "max_effect_severity",
    "truncating_fraction", "missense_inframe_fraction", "splice_fraction", "mean_caller_support",
]


def build(cohort, mutation_tsv: Path, links: Path, info: Path, output_root: Path, num_genes: int):
    ids = cohort["sample_id"].tolist()
    features = aggregate_patient_gene_features(load_mutation_table(mutation_tsv, set(ids)))
    ppi = load_string_ppi(links, info, min_score=700)
    for fold in range(5):
        held = cohort["heldout_fold"] == fold
        train_ids = cohort.loc[~held, "sample_id"].tolist()
        panel = choose_fold_gene_panel(features, set(train_ids), ppi, num_genes)
        edges = make_edge_index(panel, ppi)
        metadata = {
            "fold": fold, "cohort_sample_ids": ids, "train_sample_ids": train_ids,
            "heldout_sample_ids": cohort.loc[held, "sample_id"].tolist(),
            "num_genes": num_genes, "node_feature_dim": len(FEATURE_NAMES),
            "gene_names": panel, "edge_index": edges, "min_string_score": 700,
            "feature_names": FEATURE_NAMES,
        }
        folder = output_root / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=False)
        torch.save(metadata, folder / "_graph_metadata.pt")
        for sid in ids:
            x = patient_feature_tensor(sid, panel, features)
            torch.save({"x": x, "edge_index": edges, "available": torch.tensor(True),
                        "sample_id": sid}, folder / f"{sid}.pt")
        LOGGER.info("Fold %d: wrote %d mutation graphs", fold, len(ids))
