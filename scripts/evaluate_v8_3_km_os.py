#!/usr/bin/env python3
"""Five-fold OS Kaplan-Meier analysis of frozen V8.3 checkpoints.

Each fold is run in a fresh process. The high-risk cutoff is that fold's
training-patient median risk. Model selection may use validation outcomes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from torch.utils.data import DataLoader, Subset

if __package__:
    from . import evaluate_v8_3_subtypes as base
else:
    import evaluate_v8_3_subtypes as base


def context(config_path: Path, cancer: str):
    cfg = yaml.safe_load(config_path.read_text())
    run_dir = Path(cfg["output_path"]) / cfg["run_name"]
    trains, vals = base.read_folds(run_dir, int(cfg["num_folds"]))
    checkpoints = [run_dir / f"fold_{i}" / "prognosis-best.pth.tar" for i in range(5)]
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    raw = pd.read_csv(cfg["data"]["csv_path"], dtype={"sample_id": str})
    needed = {"sample_id", "survival_time", "survival_event"}
    if not needed.issubset(raw.columns) or not raw.sample_id.is_unique:
        raise ValueError("Raw OS labels require unique sample_id, survival_time, survival_event")
    raw = raw.set_index("sample_id")
    complete = set(pd.concat(vals).sample_id)
    if not complete.issubset(raw.index):
        raise ValueError("Saved validation patients are missing from raw OS labels")
    outcome = raw.loc[list(complete), ["survival_time", "survival_event"]]
    # The original OS cohorts include time-zero rows. Preserve the training
    # cohort for the primary analysis, and report a positive-time sensitivity.
    if not np.isfinite(outcome.to_numpy(dtype=float)).all() or (outcome.survival_time.astype(float) < 0).any():
        raise ValueError("Non-finite OS labels or negative OS follow-up")
    if not set(outcome.survival_event.astype(float).unique()).issubset({0, 1}):
        raise ValueError("OS events must be binary")
    audit = {"cancer": cancer, "config": str(config_path), "checkpoint_run": str(run_dir),
             "patient_count": len(complete), "event_count": int(outcome.survival_event.sum()),
             "zero_followup_count": int(outcome.survival_time.astype(float).eq(0).sum()),
             "cutoff": "median model risk in the training split of each fold",
             "risk_direction": "higher score means higher OS hazard"}
    return cfg, trains, vals, checkpoints, raw, audit


def predict_risk(model, dataset, allowed: set[str], device, batch_size: int):
    rows = dataset.base.df.sample_id.astype(str).tolist()
    indices = [i for i, sid in enumerate(rows) if sid in allowed]
    if len(indices) != len(allowed):
        raise ValueError("Dataset IDs do not cover requested fold")
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    ids, risk, event = [], [], []
    model.eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with torch.inference_mode():
        for batch in loader:
            clinical = batch["clinical_text"]
            mask = clinical["attention_mask"].to(device)
            length = max(1, int(mask.sum(dim=1).max().item()))
            kwargs = {
                "text_input_ids": clinical["input_ids"][:, :length].to(device),
                "text_attention_mask": mask[:, :length],
                "text_token_type_ids": clinical["token_type_ids"][:, :length].to(device),
                "surv_time": batch["survival_time"].to(device),
                "surv_event": batch["survival_event"].to(device),
                "task": "prognosis", "drop_prob": 0.0,
            }
            kwargs.update({k: batch[k].to(device, dtype=dtype) for k in base.FLOAT_KEYS})
            kwargs.update({k: batch[k].to(device, dtype=torch.long) for k in base.LONG_KEYS})
            kwargs.update({k: batch[k].to(device, dtype=torch.bool) for k in base.BOOL_KEYS})
            with torch.autocast(device.type, dtype=torch.bfloat16):
                result = model(**kwargs)
            score = result[1] if isinstance(result, tuple) else result
            values = score.detach().float().cpu().reshape(-1).numpy()
            if len(values) != len(batch["sample_id"]) or not np.isfinite(values).all():
                raise ValueError("Invalid prognosis score shape or value")
            ids.extend(batch["sample_id"])
            risk.extend(values.tolist())
            event.extend(batch["survival_event"].reshape(-1).tolist())
    if len(ids) != len(allowed) or set(ids) != allowed:
        raise ValueError("Incomplete risk inference")
    return pd.DataFrame({"sample_id": ids, "risk": risk, "dataset_event": event})


def fold_mode(args, staging: Path, ctx):
    cfg, trains, vals, checkpoints, raw, audit = ctx
    fold = args.fold
    if fold is None or fold not in range(5):
        raise ValueError("--fold must be 0..4")
    dest = staging / f"fold_{fold}.csv"
    meta_dest = staging / f"fold_{fold}.json"
    if dest.exists() or meta_dest.exists():
        raise FileExistsError(f"Refusing to overwrite fold {fold}")
    manager = base.build_manager(cfg)
    train_ds, val_ds, *_ = manager.resplit_data(fold_idx=fold)
    train_ids = set(train_ds.base.df.sample_id.astype(str))
    val_ids = set(val_ds.base.df.sample_id.astype(str))
    if train_ids != set(trains[fold].sample_id) or val_ids != set(vals[fold].sample_id):
        raise ValueError(f"Fold {fold}: reconstructed cohort differs from saved split")
    if {sid[:12] for sid in train_ids} & {sid[:12] for sid in val_ids}:
        raise ValueError(f"Fold {fold}: patient-level train/test overlap")
    device = torch.device(args.device)
    model = base.build_model(cfg, fold, checkpoints[fold]).to(device)
    train = predict_risk(model, train_ds, train_ids, device, args.batch_size)
    val = predict_risk(model, val_ds, val_ids, device, args.batch_size)
    cutoff = float(train.risk.median())
    val["patient_id"] = val.sample_id.str[:12]
    val["time"] = raw.loc[val.sample_id, "survival_time"].to_numpy(dtype=float)
    val["event"] = raw.loc[val.sample_id, "survival_event"].to_numpy(dtype=int)
    if not np.array_equal(val.event.to_numpy(), val.dataset_event.to_numpy(dtype=int)):
        raise ValueError(f"Fold {fold}: event labels differ from data loader")
    val = val.drop(columns="dataset_event")
    val["fold"] = fold
    val["train_median_risk"] = cutoff
    val["risk_group"] = np.where(val.risk > cutoff, "High", "Low")
    c_index = float(concordance_index(val.time, -val.risk, val.event))
    checkpoint = torch.load(checkpoints[fold], map_location="cpu", weights_only=False)
    meta = {"fold": fold, "n_train": len(train), "n_test": len(val),
            "events_test": int(val.event.sum()), "high_test": int(val.risk_group.eq("High").sum()),
            "train_median_risk": cutoff, "heldout_c_index": c_index,
            "checkpoint_best_metric": float(checkpoint["best_metric"]),
            "checkpoint": str(checkpoints[fold])}
    staging.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as handle:
        val.to_csv(handle, index=False)
    with meta_dest.open("x", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, allow_nan=False)
    print("KM_FOLD_DONE", args.cancer, fold, json.dumps(meta), flush=True)


def aggregate(args, output: Path, staging: Path, ctx):
    _, _, vals, _, raw, audit = ctx
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output}")
    frames, fold_meta = [], []
    for fold in range(5):
        frame = pd.read_csv(staging / f"fold_{fold}.csv", dtype={"sample_id": str, "patient_id": str})
        with (staging / f"fold_{fold}.json").open(encoding="utf-8") as handle:
            meta = json.load(handle)
        expected = set(vals[fold].sample_id)
        if len(frame) != len(expected) or not frame.sample_id.is_unique or set(frame.sample_id) != expected:
            raise ValueError(f"Fold {fold}: incomplete or duplicate held-out rows")
        if not frame.fold.eq(fold).all() or not frame.patient_id.eq(frame.sample_id.str[:12]).all():
            raise ValueError(f"Fold {fold}: patient IDs or fold assignment mismatch")
        if not np.isfinite(frame[["risk", "time", "train_median_risk"]].to_numpy()).all():
            raise ValueError(f"Fold {fold}: non-finite scores or times")
        if not np.array_equal(frame.event.to_numpy(dtype=int),
                              raw.loc[frame.sample_id, "survival_event"].to_numpy(dtype=int)):
            raise ValueError(f"Fold {fold}: events changed from source")
        if frame.risk_group.tolist() != np.where(frame.risk > frame.train_median_risk, "High", "Low").tolist():
            raise ValueError(f"Fold {fold}: risk groups do not match train-only cutoff")
        frames.append(frame)
        fold_meta.append(meta)
    oof = pd.concat(frames, ignore_index=True)
    if oof.patient_id.duplicated().any() or len(oof) != audit["patient_count"]:
        raise ValueError("A patient is missing or appears in multiple held-out folds")
    high, low = oof[oof.risk_group.eq("High")], oof[oof.risk_group.eq("Low")]
    if min(len(high), len(low)) < 2 or min(high.event.sum(), low.event.sum()) < 1:
        raise ValueError("Too few patients/events in a KM risk group")
    test = logrank_test(high.time, low.time, high.event, low.event)
    positive = oof[oof.time.gt(0)]
    positive_high = positive[positive.risk_group.eq("High")]
    positive_low = positive[positive.risk_group.eq("Low")]
    positive_test = (logrank_test(positive_high.time, positive_low.time,
                                 positive_high.event, positive_low.event)
                     if min(len(positive_high), len(positive_low)) >= 2
                     and min(positive_high.event.sum(), positive_low.event.sum()) >= 1
                     else None)
    summary = {"protocol": "frozen V8.3 OS checkpoint, five-fold validation KM",
               "threshold": "per-fold training-risk median",
               "cutoff_rule": "High if risk > training median, else Low",
               "time_unit": "as supplied by source OS CSV (not converted)",
               "pooled_n": len(oof), "pooled_events": int(oof.event.sum()),
               "high_n": len(high), "low_n": len(low),
               "high_events": int(high.event.sum()), "low_events": int(low.event.sum()),
               "logrank_chi2": float(test.test_statistic),
               "logrank_p": float(test.p_value),
               "positive_time_sensitivity_n": len(positive),
               "positive_time_sensitivity_logrank_p": (
                   float(positive_test.p_value) if positive_test is not None else None),
               "folds": fold_meta, "audit": audit}
    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    for name, group, color in (("High risk", high, "#c23b41"),
                               ("Low risk", low, "#3478a8")):
        km = KaplanMeierFitter()
        km.fit(group.time, group.event, label=f"{name} (n={len(group)})")
        km.plot_survival_function(ax=ax, ci_show=True, color=color)
    ax.set(title=f"{args.cancer} OS | five-fold validation | log-rank p={test.p_value:.3g}",
           xlabel="OS follow-up (source units)", ylabel="Survival probability", ylim=(0, 1.02))
    ax.grid(alpha=0.18)
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "km_os.png", dpi=220)
    fig.savefig(output / "km_os.svg")
    plt.close(fig)
    with (output / "oof_risk_groups.csv").open("x", encoding="utf-8") as handle:
        oof.to_csv(handle, index=False)
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print("KM_DONE", args.cancer, output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cancer", choices=base.CANCERS, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["audit", "fold", "aggregate"], required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    ctx = context(args.config, args.cancer)
    if args.mode == "audit":
        print("KM_AUDIT", json.dumps(ctx[-1], ensure_ascii=False), flush=True)
        return
    run_name = ctx[0]["run_name"]
    output = args.output_root / args.cancer / run_name
    staging = args.output_root / "staging" / args.cancer / run_name
    if args.mode == "fold":
        fold_mode(args, staging, ctx)
    else:
        aggregate(args, output, staging, ctx)


if __name__ == "__main__":
    main()
