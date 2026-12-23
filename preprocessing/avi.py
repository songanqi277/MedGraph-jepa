#!/usr/bin/env python3
"""Augment eight-feature mutation graphs with locally cached AlphaGenome Atlas scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


SCALAR_FEATURES = [
    "avi_mean_signed_log1p",
    "avi_mean_abs_log1p",
    "avi_max_abs_log1p",
    "avi_snv_coverage",
]

MECHANISM_SOURCES = {
    "avi_mechanism_splicing": ["avi_merged_splicing"],
    "avi_mechanism_chromatin_accessibility": [
        "avi_max_abs_atac",
        "avi_max_abs_dnase",
    ],
    "avi_mechanism_tf_histone": [
        "avi_max_abs_chip_tf",
        "avi_max_abs_chip_histone",
    ],
    "avi_mechanism_transcription_initiation": [
        "avi_max_abs_cage",
        "avi_max_abs_procap",
    ],
    "avi_mechanism_3d_regulation": ["avi_max_abs_contact_maps"],
    "avi_mechanism_transcript_processing": [
        "avi_max_abs_rna_seq",
        "avi_max_abs_polyadenylation",
    ],
    "avi_mechanism_protein_function": [
        "avi_alphamissense",
        "avi_protein_termination",
        "avi_start_lost",
        "avi_stop_lost",
    ],
    "avi_mechanism_evolutionary_constraint": [
        "avi_cactus_241_way",
        "avi_phastcons_470_way",
    ],
}


def signed_log1p(values: pd.Series) -> pd.Series:
    array = pd.to_numeric(values, errors="coerce")
    return np.sign(array) * np.log1p(np.abs(array))


def load_aggregates(
    mutation_tsv: Path, cache_path: Path, source_root: Path
) -> pd.DataFrame:
    cache = pd.read_parquet(cache_path)
    if "status" not in cache:
        raise ValueError("Missing status column in the AVI cache")
    if not (cache["status"] == "ok").all():
        bad = int((cache["status"] != "ok").sum())
        raise RuntimeError(f"AlphaGenome cache is incomplete or contains {bad} errors")

    raw = pd.read_csv(
        mutation_tsv,
        sep="\t",
        compression="gzip",
        usecols=["sample", "gene", "chrom", "start", "ref", "alt"],
        low_memory=False,
    )
    raw["sample_id"] = raw["sample"].astype(str).str[:15]

    panel_genes: set[str] = set()
    cohort_ids: set[str] = set()
    for fold in range(5):
        metadata = torch.load(
            source_root / f"fold_{fold}" / "_graph_metadata.pt",
            map_location="cpu",
            weights_only=False,
        )
        panel_genes.update(map(str, metadata["gene_names"]))
        cohort_ids.update(map(str, metadata["cohort_sample_ids"]))
    raw = raw[
        raw["sample_id"].isin(cohort_ids) & raw["gene"].astype(str).isin(panel_genes)
    ].copy()
    raw["chrom"] = raw["chrom"].astype(str)
    raw["position"] = pd.to_numeric(raw["start"], errors="coerce")
    raw["ref"] = raw["ref"].astype(str).str.upper()
    raw["alt"] = raw["alt"].astype(str).str.upper()
    raw["is_standard_snv"] = (
        raw["chrom"].str.fullmatch(r"chr(?:[1-9]|1[0-9]|2[0-2]|X|Y)")
        & raw["position"].notna()
        & raw["ref"].str.fullmatch(r"[ACGT]")
        & raw["alt"].str.fullmatch(r"[ACGT]")
        & (raw["ref"] != raw["alt"])
    )
    raw["position"] = raw["position"].fillna(-1).astype(np.int64)

    score_columns = [
        "chrom",
        "position",
        "ref",
        "alt",
        "avi_score",
        *sorted({item for values in MECHANISM_SOURCES.values() for item in values}),
    ]
    merged = raw.merge(
        cache[score_columns],
        how="left",
        on=["chrom", "position", "ref", "alt"],
        validate="many_to_one",
    )
    missing_snv = merged["is_standard_snv"] & merged["avi_score"].isna()
    if missing_snv.any():
        raise RuntimeError(
            f"{int(missing_snv.sum())} standard SNV rows lack cached AVI scores"
        )

    merged["avi_signed_log1p"] = signed_log1p(merged["avi_score"])
    merged["avi_abs_log1p"] = np.log1p(np.abs(merged["avi_score"]))
    for column in sorted(
        {item for values in MECHANISM_SOURCES.values() for item in values}
    ):
        merged[column + "_scaled"] = np.log1p(np.abs(merged[column]))

    grouped_rows = []
    for (sample_id, gene), frame in merged.groupby(["sample_id", "gene"], sort=False):
        scored = frame[frame["avi_score"].notna()]
        row = {
            "sample_id": sample_id,
            "gene": gene,
            "avi_mean_signed_log1p": float(scored["avi_signed_log1p"].mean())
            if len(scored)
            else 0.0,
            "avi_mean_abs_log1p": float(scored["avi_abs_log1p"].mean())
            if len(scored)
            else 0.0,
            "avi_max_abs_log1p": float(scored["avi_abs_log1p"].max())
            if len(scored)
            else 0.0,
            "avi_snv_coverage": float(len(scored) / len(frame)),
        }
        for output_name, inputs in MECHANISM_SOURCES.items():
            scaled = [name + "_scaled" for name in inputs]
            row[output_name] = (
                float(scored[scaled].mean(axis=1).mean()) if len(scored) else 0.0
            )
        grouped_rows.append(row)
    if not grouped_rows:
        raise ValueError("No mutation records matched the selected genes and samples")
    return pd.DataFrame(grouped_rows)


def feature_matrix(
    sample_id: str,
    genes: list[str],
    indexed: pd.DataFrame,
    feature_names: list[str],
) -> torch.Tensor:
    output = torch.zeros((len(genes), len(feature_names)), dtype=torch.float32)
    for gene_index, gene in enumerate(genes):
        key = (sample_id, gene)
        if key not in indexed.index:
            continue
        row = indexed.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        output[gene_index] = torch.tensor(
            [float(row[name]) for name in feature_names], dtype=torch.float32
        )
    return output


def build_version(
    source_root: Path,
    output_root: Path,
    aggregates: pd.DataFrame,
    extra_features: list[str],
    cache_path: Path,
) -> None:
    indexed = aggregates.set_index(["sample_id", "gene"])
    for fold in range(5):
        source_fold = source_root / f"fold_{fold}"
        output_fold = output_root / f"fold_{fold}"
        output_fold.mkdir(parents=True, exist_ok=False)
        metadata = torch.load(
            source_fold / "_graph_metadata.pt",
            map_location="cpu",
            weights_only=False,
        )
        genes = list(metadata["gene_names"])
        new_metadata = dict(metadata)
        new_metadata["node_feature_dim"] = int(metadata["node_feature_dim"]) + len(
            extra_features
        )
        new_metadata["feature_names"] = list(metadata["feature_names"]) + extra_features
        new_metadata["alphagenome_cache"] = str(cache_path)
        new_metadata["alphagenome_features"] = extra_features
        torch.save(new_metadata, output_fold / "_graph_metadata.pt")

        expected_ids = list(map(str, metadata["cohort_sample_ids"]))
        for sample_id in expected_ids:
            graph = torch.load(
                source_fold / f"{sample_id}.pt",
                map_location="cpu",
                weights_only=False,
            )
            extra = feature_matrix(
                sample_id, genes, indexed=indexed, feature_names=extra_features
            )
            graph = dict(graph)
            graph["x"] = torch.cat([graph["x"].float(), extra], dim=1)
            if not torch.isfinite(graph["x"]).all():
                raise ValueError(f"Non-finite AVI features in fold {fold}")
            if graph["x"].shape != (len(genes), new_metadata["node_feature_dim"]):
                raise RuntimeError(
                    f"Unexpected tensor shape for fold={fold} sample={sample_id}: "
                    f"{tuple(graph['x'].shape)}"
                )
            torch.save(graph, output_fold / f"{sample_id}.pt")
        print(
            f"built fold={fold} root={output_root} dim={new_metadata['node_feature_dim']}",
            flush=True,
        )
