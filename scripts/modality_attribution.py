#!/usr/bin/env python3
"""Compute exact four-modality Shapley contributions from five fixed-mask CSVs."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

MODALITIES = tuple("PRMC")


def read_utilities(path: Path, fold: int) -> tuple[str, dict[frozenset[str], float]]:
    frame = pd.read_csv(path, dtype={"setting": str, "cancer": str})
    required = {"fold", "cancer", "kind", "setting", "c_index"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    fixed = frame[frame.kind.eq("fixed")]
    if len(fixed) != 15 or not fixed.fold.eq(fold).all():
        raise ValueError(f"{path}: expected 15 fixed scores for fold {fold}")
    if fixed.cancer.isna().any() or fixed.cancer.nunique() != 1:
        raise ValueError(f"{path}: a single cohort is required")
    values = {frozenset(): 0.5}
    for row in fixed.itertuples(index=False):
        setting = str(row.setting)
        combo = frozenset(setting)
        score = float(row.c_index)
        if combo in values or not combo.issubset(MODALITIES) or len(combo) != len(setting):
            raise ValueError(f"{path}: repeated or invalid subset {setting}")
        if not 0 <= score <= 1:
            raise ValueError(f"{path}: invalid C-index for {setting}")
        values[combo] = score
    return str(fixed.cancer.iloc[0]), values


def exact_contribution(values: dict[frozenset[str], float]) -> dict[str, Any]:
    universe = frozenset(MODALITIES)
    expected = {frozenset(combo) for size in range(5) for combo in itertools.combinations(MODALITIES, size)}
    missing = expected.difference(values)
    if missing:
        raise RuntimeError(f"Missing subset utilities: {sorted(''.join(sorted(item)) for item in missing)}")
    phi: dict[str, float] = {}
    for modality in MODALITIES:
        others = [item for item in MODALITIES if item != modality]
        score = 0.0
        for size in range(4):
            weight = math.factorial(size) * math.factorial(3 - size) / math.factorial(4)
            for subset_tuple in itertools.combinations(others, size):
                subset = frozenset(subset_tuple)
                score += weight * (values[subset | {modality}] - values[subset])
        phi[modality] = score
    full = values[universe]
    delta = {item: full - values[universe - {item}] for item in MODALITIES}
    denominator = sum(abs(value) for value in phi.values())
    proportions = {item: abs(phi[item]) / denominator for item in MODALITIES} if denominator else {}
    dominance = proportions.get("P") if proportions else None
    effective = 1.0 / sum(value * value for value in proportions.values()) if proportions else None
    return {
        "full_c_index": full,
        "shapley_signed": phi,
        "masking_delta_c": delta,
        "absolute_contribution_proportion": proportions,
        "wsi_dominance_ratio": dominance,
        "effective_modality_number": effective,
        "shapley_efficiency_residual": sum(phi.values()) - (full - 0.5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.output_dir}")
    rows = []
    for fold in range(5):
        cancer, utilities = read_utilities(args.input_dir / f"fold_{fold}.csv", fold)
        if rows and cancer != rows[0]["cancer"]:
            raise ValueError("Cohort changed between folds")
        result = exact_contribution(utilities)
        row = {"cancer": cancer, "fold": fold}
        for key in ("full_c_index", "wsi_dominance_ratio", "effective_modality_number",
                    "shapley_efficiency_residual"):
            row[key] = result[key]
        for modality in MODALITIES:
            row[f"shapley_{modality}"] = result["shapley_signed"][modality]
            row[f"abs_share_{modality}"] = result["absolute_contribution_proportion"].get(modality)
            row[f"masking_delta_{modality}"] = result["masking_delta_c"][modality]
        rows.append(row)

    table = pd.DataFrame(rows)
    numeric = table.drop(columns=["cancer", "fold"]).astype(float)
    summary = pd.DataFrame({
        "cancer": cancer,
        "defined_folds": numeric.count(),
        "mean": numeric.mean(),
        "std_between_folds": numeric.std(ddof=1),
    }).rename_axis("metric")
    shares = numeric[[f"abs_share_{modality}" for modality in MODALITIES]]
    concentration = None
    if shares.notna().all().all():
        entropy = -sum(p * math.log(p) for p in shares.mean() if p > 0)
        concentration = 1 - entropy / math.log(len(MODALITIES))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "per_fold_contribution.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv")
    report = {"cancer": cancer, "empty_set_utility": 0.5,
              "concentration_of_mean_shares": concentration}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("ATTRIBUTION_DONE", cancer, args.output_dir)


if __name__ == "__main__":
    main()
