"""Build matched five-fold OS graphs using the paths in a full-model YAML file."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch
import yaml


def cohort_with_folds(config: dict, genome: Path) -> pd.DataFrame:
    data = config["data"]
    if config["num_folds"] != 5:
        raise ValueError("These graph builders use five folds")
    cohort = pd.read_csv(data["csv_path"], dtype={"sample_id": str})
    required = {"sample_id", "survival_time", "survival_event"}
    if not required.issubset(cohort):
        raise ValueError(f"Missing cohort columns: {sorted(required - set(cohort))}")
    for path in [data["path_pt_path"], data["text_pt_path"], data["tran_pt_path"], genome]:
        keys = set(torch.load(path, map_location="cpu", weights_only=False))
        cohort = cohort[cohort["sample_id"].isin(keys)]
    cohort = cohort.reset_index(drop=True)
    ids = cohort["sample_id"]
    if cohort.empty or ids.duplicated().any() or not ids.str.fullmatch(r"TCGA-[A-Za-z0-9-]+").fillna(False).all():
        raise ValueError("Expected a nonempty cohort of unique TCGA sample IDs")
    if not cohort.survival_event.isin([0, 1]).all() or not cohort.survival_time.between(0, float("inf"), inclusive="left").all():
        raise ValueError("Expected binary events and finite, nonnegative OS times")
    if "patient_heldout_fold" in cohort:
        folds = cohort.patient_heldout_fold
        if folds.isna().any() or set(folds) != set(range(5)):
            raise ValueError("Expected patient_heldout_fold labels 0 through 4")
        cohort["heldout_fold"] = folds.astype(int)
    else:
        bins = pd.qcut(cohort.survival_time, q=4, labels=False, duplicates="drop")
        strata = [f"{int(event)}_{int(group)}" for event, group in zip(cohort.survival_event, bins)]
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=config["seed"])
        cohort["heldout_fold"] = -1
        for fold, (_, heldout) in enumerate(splitter.split(cohort, strata)):
            cohort.loc[heldout, "heldout_fold"] = fold
    if (cohort.groupby(ids.str[:12]).heldout_fold.nunique() > 1).any():
        raise ValueError("Patient overlap across folds. Supply patient_heldout_fold in the cohort CSV.")
    return cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cancer", choices=["STAD", "BRCA"], required=True)
    parser.add_argument("--stage", choices=["mutation", "avi", "rna"], required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/TCGA/Org"))
    parser.add_argument("--genome", type=Path, help="Sample-keyed genome dictionary for cohort filtering")
    parser.add_argument("--base-graphs", type=Path, help="Eight-feature mutation graph directory")
    parser.add_argument("--ppi-root", type=Path, default=Path("data/mutation_ppi"))
    parser.add_argument("--cache", type=Path, help="Local AVI Parquet file for the avi stage")
    parser.add_argument("--gene-info", type=Path, default=Path("data/pathway/bulkformer_gene_info.csv"))
    parser.add_argument("--gmt", type=Path, default=Path("data/pathway/reactome_human.gmt"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = yaml.safe_load(args.config.read_text())
    data = config["data"]
    cancer = args.cancer
    genome = args.genome or Path(f"data/TCGA/TCGA_genome/TCGA-{cancer}.pt")
    base = args.base_graphs or Path(f"data/TCGA/TCGA_mutation/{cancer}_ppi_base")
    raw = args.raw_root / f"TCGA-{cancer}.somaticmutation_wxs.tsv.gz"
    if config["models"]["mutation_feature_dim"] != 20:
        parser.error("Use the full-model configuration with 20 mutation features")
    if args.stage == "avi":
        from . import avi

        if args.cache is None:
            parser.error("--stage avi requires --cache")
        values = avi.load_aggregates(raw, args.cache, base)
        avi.build_version(base, Path(data["mutation_graph_root"]), values,
                          avi.SCALAR_FEATURES + list(avi.MECHANISM_SOURCES), args.cache)
        return
    cohort = cohort_with_folds(config, genome)
    if "cancer_type" in cohort and not cohort["cancer_type"].eq(cancer).all():
        raise ValueError("The cohort cancer_type does not match --cancer")
    cohort["cancer_type"] = cancer
    if args.stage == "mutation":
        from . import mutation

        mutation.build(cohort, raw, args.ppi_root / "9606.protein.links.v12.5.txt.gz",
                       args.ppi_root / "9606.protein.info.v12.5.txt.gz", base,
                       config["models"]["mutation_num_genes"])
    else:
        from . import pathways

        pathways.build(cohort, args.raw_root, args.gene_info, args.gmt,
                       Path(data["tran_local_graph_dir"]))


if __name__ == "__main__":
    main()
