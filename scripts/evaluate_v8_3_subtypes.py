#!/usr/bin/env python3
"""Five-fold, patient-disjoint subtype linear probe of frozen V8.3 OS models.

The scaler and classifier see only the OS training fold. The encoder
receives no subtype labels.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.medical_dataset_v5_1_local import DatasetManager  # noqa: E402
from src.models.m3_jepe_rgcn_v8_graph_jepa import init_m3jepa  # noqa: E402

CANCERS = ("STAD", "BLCA", "BRCA", "GBMLGG", "LUAD", "UCEC", "KIRP")
FLOAT_KEYS = (
    "path_features", "tran_features", "mutation_graph_x",
    "path_local_x", "tran_local_x",
)
LONG_KEYS = (
    "mutation_graph_edge_index", "path_local_edge_index",
    "tran_local_edge_index",
)
BOOL_KEYS = (
    "mutation_graph_available", "path_local_available",
    "tran_local_available",
)


def read_folds(run_dir: Path, n_folds: int) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    if n_folds != 5:
        raise ValueError("Expected exactly five saved folds")
    trains, vals = [], []
    for fold in range(n_folds):
        directory = run_dir / f"fold_{fold}"
        train = pd.read_csv(directory / "train.csv", dtype={"sample_id": str})
        val = pd.read_csv(directory / "val.csv", dtype={"sample_id": str})
        if not train.sample_id.is_unique or not val.sample_id.is_unique:
            raise ValueError(f"Fold {fold}: duplicate sample_id")
        if set(train.sample_id) & set(val.sample_id):
            raise ValueError(f"Fold {fold}: sample overlap")
        trains.append(train)
        vals.append(val)
    all_val = pd.concat(vals, ignore_index=True)
    if not all_val.sample_id.is_unique:
        raise ValueError("A sample appears in multiple validation folds")
    complete = set(all_val.sample_id)
    for fold, (train, val) in enumerate(zip(trains, vals)):
        if set(train.sample_id) != complete - set(val.sample_id):
            raise ValueError(f"Fold {fold}: train/val do not partition the cohort")
    return trains, vals


def prepare_labels(
    cancer: str, vals: list[pd.DataFrame], label_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw_labels = pd.read_csv(label_csv, dtype=str)
    normalized_columns = {"cancer", "patient_id", "subtype"}
    if normalized_columns.issubset(raw_labels.columns):
        source = raw_labels.loc[
            raw_labels["cancer"].astype(str).str.upper().eq(cancer),
            ["patient_id", "subtype"],
        ].copy()
        source = source.rename(columns={
            "patient_id": "pan.samplesID",
            "subtype": "Subtype_Selected",
        })
        # The legacy code below filters GBMLGG as the union of GBM and LGG.
        # A normalized row has already been selected by its output cohort, so
        # this compatibility value is only used for that local filter.
        source["cancer.type"] = "GBM" if cancer == "GBMLGG" else cancer
    else:
        required = {"pan.samplesID", "cancer.type", "Subtype_Selected"}
        missing_columns = required.difference(raw_labels.columns)
        if missing_columns:
            raise ValueError(
                f"Subtype label file has neither normalized nor legacy schema; "
                f"missing legacy columns: {sorted(missing_columns)}"
            )
        source = raw_labels[["pan.samplesID", "cancer.type", "Subtype_Selected"]].copy()
    source = source[source["cancer.type"].isin(
        ["GBM", "LGG"] if cancer == "GBMLGG" else [cancer]
    )].copy()
    source["patient_id"] = source["pan.samplesID"].str[:12]
    source["Subtype_Selected"] = source["Subtype_Selected"].fillna("").str.strip()
    invalid = {"", "NA", "N/A", "nan", f"{cancer}.NA", "GBM_LGG.NA"}
    sets = source.groupby("patient_id")["Subtype_Selected"].agg(
        lambda column: set(column) - invalid
    )
    conflicts = {patient for patient, labels in sets.items() if len(labels) > 1}
    label_map = {
        patient: next(iter(labels)) for patient, labels in sets.items()
        if len(labels) == 1
    }
    cohort = pd.concat(vals, ignore_index=True)[["sample_id"]].copy()
    cohort["patient_id"] = cohort.sample_id.str[:12]
    duplicated_patients = set(cohort.loc[
        cohort.patient_id.duplicated(keep=False), "patient_id"
    ])
    cohort["label"] = cohort.patient_id.map(label_map)
    cohort["reason"] = ""
    cohort.loc[cohort.label.isna(), "reason"] = "no_unique_subtype_label"
    cohort.loc[cohort.patient_id.isin(conflicts), "reason"] = "conflicting_subtype_labels"
    cohort.loc[cohort.patient_id.isin(duplicated_patients), "reason"] = "multiple_samples_per_patient"
    valid = cohort.loc[cohort.reason.eq("")].copy()
    excluded = cohort.loc[cohort.reason.ne("")].copy()
    if valid.patient_id.duplicated().any():
        raise RuntimeError("Patient deduplication failed")
    classes = sorted(valid.label.unique().tolist())
    if len(classes) < 2:
        raise ValueError(f"{cancer}: fewer than two labeled classes")
    audit = {
        "cancer": cancer,
        "label_column": "Subtype_Selected",
        "label_file": str(label_csv),
        "cohort_sample_count": len(cohort),
        "included_patient_count": len(valid),
        "excluded_by_reason": excluded.reason.value_counts().to_dict(),
        "class_counts": valid.label.value_counts().to_dict(),
        "classes": classes,
    }
    return valid, excluded, audit


def build_manager(config: dict) -> DatasetManager:
    data = config["data"]
    return DatasetManager(
        batch_size=2, pin_mem=False, num_workers=0, world_size=1, rank=0,
        csv_path=data["csv_path"], path_pt_path=data["path_pt_path"],
        text_pt_path=data["text_pt_path"], tran_pt_path=data["tran_pt_path"],
        mutation_graph_root=data["mutation_graph_root"],
        path_local_graph_dir=data["path_local_graph_dir"],
        tran_local_graph_dir=data["tran_local_graph_dir"],
        use_path_local=bool(config["models"]["use_path_local"]),
        use_tran_local=bool(config["models"]["use_tran_local"]),
        val_split=config["eval"]["val_spilit"],
        seed=config["seed"], num_folds=config["num_folds"],
        allow_graph_metadata_subset=bool(config.get("allow_graph_metadata_subset", False)),
    )


def build_model(config: dict, fold: int, checkpoint: Path) -> torch.nn.Module:
    artifact = torch.load(config["external_knowledge_path"], map_location="cpu", weights_only=False)
    if artifact.get("schema") != "OS_JEPA_external_gene_evidence_v6_1":
        raise ValueError("Unexpected external gene evidence schema")
    graph_root = Path(config["data"]["mutation_graph_root"])
    metadata = torch.load(
        graph_root / f"fold_{fold}" / "_graph_metadata.pt",
        map_location="cpu", weights_only=False,
    )
    first_feature = ("mutation_binary_01" if config["data"].get("mutation_encoding") == "binary_01"
                     else "log1p_mutation_count")
    if metadata.get("feature_names", [None])[0] != first_feature:
        raise ValueError(f"Fold {fold}: expected mutation feature {first_feature}")
    zeros = torch.zeros(artifact["dimension"], dtype=torch.float32)
    evidence = torch.stack([
        artifact["gene_vectors"].get(gene, zeros)
        for gene in metadata["gene_names"]
    ])
    model_cfg, moe = config["models"], config["MoE"]
    model = init_m3jepa(
        text_encoder_name=model_cfg["text_encoder_name"],
        path_dim=model_cfg["path_dim"],
        mutation_feature_dim=model_cfg["mutation_feature_dim"],
        mutation_num_genes=model_cfg["mutation_num_genes"],
        tran_dim=model_cfg["tran_dim"],
        num_experts=moe["num_experts"], hidden_size=moe["hidden_size"],
        k_expert=moe["k"], dropout_rate=moe["drop"],
        use_path_local=bool(model_cfg["use_path_local"]),
        use_tran_local=bool(model_cfg["use_tran_local"]),
        ablate_pathology=bool(model_cfg.get("ablate_pathology", False)),
        ablate_transcriptome=bool(model_cfg.get("ablate_transcriptome", False)),
        prognosis_head_dropout=float(model_cfg.get("prognosis_head_dropout", 0.35)),
        prognosis_branch_drop=float(model_cfg.get("prognosis_branch_drop", 0.25)),
        prognosis_detach_backbone=bool(model_cfg.get("prognosis_detach_backbone", True)),
        evidence_gene_matrix=evidence,
        opf_config=config["orthogonal"],
        graph_jepa_config=config["graph_jepa"],
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {key.removeprefix("module."): value for key, value in saved["mm_jepa"].items()}
    matrix = state.get("external_gene_matrix")
    if matrix is None or not torch.equal(matrix, evidence.to(matrix.dtype)):
        raise ValueError(f"Fold {fold}: checkpoint and gene evidence do not match")
    incompatible = model.load_state_dict(state, strict=False)
    missing_non_text = [key for key in incompatible.missing_keys if not key.startswith("text_model.") or "lora" in key or "modules_to_save" in key]
    if incompatible.unexpected_keys or missing_non_text:
        raise ValueError(f"Checkpoint mismatch: unexpected={incompatible.unexpected_keys[:8]}, missing_non_text={missing_non_text[:8]}")
    print("CHECKPOINT_LOAD", fold, "omitted_frozen_text_keys=", len(incompatible.missing_keys), flush=True)
    return model


def embeddings(model, dataset, allowed: set[str], device, batch_size: int):
    rows = dataset.base.df.sample_id.astype(str).tolist()
    indices = [idx for idx, sample_id in enumerate(rows) if sample_id in allowed]
    if len(indices) != len(allowed):
        raise ValueError("Dataset and labeled fold IDs differ")
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    sample_ids, vectors = [], []
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            clinical = batch["clinical_text"]
            mask = clinical["attention_mask"].to(device)
            length = max(1, int(mask.sum(dim=1).max().item()))
            kwargs = {
                "text_input_ids": clinical["input_ids"][:, :length].to(device),
                "text_attention_mask": mask[:, :length],
                "text_token_type_ids": clinical["token_type_ids"][:, :length].to(device),
                "task": "cluster", "drop_prob": 0.0,
            }
            kwargs.update({key: batch[key].to(device, dtype=dtype) for key in FLOAT_KEYS})
            kwargs.update({key: batch[key].to(device, dtype=torch.long) for key in LONG_KEYS})
            kwargs.update({key: batch[key].to(device, dtype=torch.bool) for key in BOOL_KEYS})
            with torch.autocast(device.type, dtype=torch.bfloat16):
                fused = model(**kwargs)
                if model.opf_enabled:
                    fused = model.opf.predicted_state(fused)
            if fused.ndim != 2 or not torch.isfinite(fused.float()).all():
                raise ValueError("Invalid fused embedding")
            sample_ids.extend(batch["sample_id"])
            vectors.append(fused.float().cpu().numpy())
    if not vectors:
        raise ValueError("No labeled samples in this fold")
    array = np.concatenate(vectors)
    if len(sample_ids) != len(allowed) or set(sample_ids) != allowed:
        raise ValueError("Embedding sample IDs are incomplete")
    return pd.DataFrame(array, index=sample_ids)


def scores(y: np.ndarray, p: np.ndarray, classes: list[str]) -> dict:
    predictions = p.argmax(axis=1)
    result = {
        "n": len(y),
        "macro_f1": float(f1_score(y, predictions, labels=np.arange(len(classes)),
                                    average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
    }
    aucs, aprs = {}, {}
    for idx, label in enumerate(classes):
        binary = (y == idx).astype(int)
        aucs[label] = (float(roc_auc_score(binary, p[:, idx]))
                       if 0 < binary.sum() < len(binary) else None)
        aprs[label] = (float(average_precision_score(binary, p[:, idx]))
                       if binary.sum() else None)
    result["per_class_auroc"] = aucs
    result["per_class_auprc"] = aprs
    result["macro_auroc"] = (float(np.mean(list(aucs.values())))
                             if all(v is not None for v in aucs.values()) else None)
    result["macro_auprc"] = (float(np.mean(list(aprs.values())))
                             if all(v is not None for v in aprs.values()) else None)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cancer", choices=CANCERS, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    config = yaml.safe_load(args.config.read_text())
    run_dir = Path(config["output_path"]) / config["run_name"]
    trains, vals = read_folds(run_dir, int(config["num_folds"]))
    valid, excluded, audit = prepare_labels(args.cancer, vals, args.labels)
    audit.update({"config": str(args.config), "checkpoint_run": str(run_dir)})
    print("LABEL_AUDIT", json.dumps(audit, ensure_ascii=False), flush=True)
    if args.audit_only:
        return
    output = args.output_root / args.cancer / config["run_name"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Result directory is not empty; refusing overwrite: {output}")
    checkpoints = [run_dir / f"fold_{fold}" / "prognosis-best.pth.tar"
                   for fold in range(config["num_folds"])]
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(f"Five-fold prognosis checkpoint missing: {path}")
    device = torch.device(args.device)
    manager = build_manager(config)
    classes = audit["classes"]
    label_lookup = valid.set_index("sample_id").label.to_dict()
    predictions = []
    fold_results = []
    for fold in range(config["num_folds"]):
        train_ds, val_ds, *_ = manager.resplit_data(fold_idx=fold)
        train_ids = set(train_ds.base.df.sample_id.astype(str))
        val_ids = set(val_ds.base.df.sample_id.astype(str))
        if train_ids != set(trains[fold].sample_id) or val_ids != set(vals[fold].sample_id):
            raise ValueError(f"Fold {fold}: reconstructed data split differs from saved split")
        train_ids &= label_lookup.keys()
        val_ids &= label_lookup.keys()
        if not train_ids or not val_ids:
            raise ValueError(f"Fold {fold}: no labeled training or validation patients")
        if {sid[:12] for sid in train_ids} & {sid[:12] for sid in val_ids}:
            raise ValueError(f"Fold {fold}: patient overlap after filtering")
        model = build_model(config, fold, checkpoints[fold]).to(device)
        if args.smoke:
            x = embeddings(model, train_ds, set(sorted(train_ids)[:2]), device, args.batch_size)
            print("SMOKE_OK", args.cancer, fold, x.shape, flush=True)
            return
        x_train = embeddings(model, train_ds, train_ids, device, args.batch_size)
        x_val = embeddings(model, val_ds, val_ids, device, args.batch_size)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        y_train = np.array([classes.index(label_lookup[sid]) for sid in x_train.index])
        y_val = np.array([classes.index(label_lookup[sid]) for sid in x_val.index])
        if set(y_train) != set(range(len(classes))):
            raise ValueError(f"Fold {fold}: at least one subtype absent from training labels")
        classifier = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs"
        ))
        classifier.fit(x_train.to_numpy(), y_train)
        probability = classifier.predict_proba(x_val.to_numpy())
        fold_metric = scores(y_val, probability, classes)
        fold_metric.update({"fold": fold, "train_n": len(x_train), "test_n": len(x_val),
                            "checkpoint": str(checkpoints[fold])})
        fold_results.append(fold_metric)
        frame = pd.DataFrame(probability, columns=[f"prob_{i}" for i in range(len(classes))])
        frame.insert(0, "sample_id", x_val.index.tolist())
        frame.insert(1, "patient_id", [sid[:12] for sid in x_val.index])
        frame.insert(2, "fold", fold)
        frame.insert(3, "label", [label_lookup[sid] for sid in x_val.index])
        frame.insert(4, "predicted_label", [classes[i] for i in probability.argmax(axis=1)])
        predictions.append(frame)
        print("FOLD_DONE", args.cancer, fold, json.dumps(fold_metric, ensure_ascii=False), flush=True)
    oof = pd.concat(predictions, ignore_index=True)
    if oof.patient_id.duplicated().any() or set(oof.sample_id) != set(valid.sample_id):
        raise ValueError("OOF predictions do not cover exactly one row per included patient")
    y = np.array([classes.index(v) for v in oof.label])
    p = oof[[f"prob_{i}" for i in range(len(classes))]].to_numpy()
    summary = {"protocol": "frozen V8.3 OS prognosis checkpoint + train-fold multinomial logistic probe",
               "feature": "joint embedding with available modalities and OPF predicted_state if enabled",
               "primary_estimate": "pooled five-fold out-of-fold patient predictions",
               "audit": audit, "pooled": scores(y, p, classes), "folds": fold_results}
    output.mkdir(parents=True, exist_ok=True)
    excluded.to_csv(output / "excluded.csv", index=False)
    oof.to_csv(output / "oof_predictions.csv", index=False)
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
    print("SUBTYPE_DONE", output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
