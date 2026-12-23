#!/usr/bin/env python3
"""Evaluate fixed and random modality masks on five frozen OS checkpoints.

Use the training config for each full or ablated model and a separate output
root for each run. The script preserves the availability-based cohort filter.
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
from lifelines.utils import concordance_index
from torch.utils.data import DataLoader, Subset

if __package__:
    from . import evaluate_v8_3_km_os as km
    from . import evaluate_v8_3_subtypes as base
else:
    import evaluate_v8_3_km_os as km
    import evaluate_v8_3_subtypes as base

MODS = "PRMC"  # pathology, RNA, mutation graph, clinical
COMBOS = ["P", "R", "M", "C", "PR", "PM", "PC", "RM", "RC", "MC",
          "PRM", "PRC", "PMC", "RMC", "PRMC"]
RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9)


def available(batch):
    p = bool(batch["path_features"].abs().sum() > 1e-6) and bool(batch["path_local_available"].all())
    r = bool(batch["tran_features"].abs().sum() > 1e-6) and bool(batch["tran_local_available"].all())
    m = bool(batch["mutation_graph_available"].all())
    c = bool(batch["clinical_text"]["attention_mask"].sum() > 0)
    return p, r, m, c


def eligibility(dataset, allowed):
    ids = dataset.base.df.sample_id.astype(str).tolist()
    index = {sid: i for i, sid in enumerate(ids) if sid in allowed}
    if set(index) != set(allowed):
        raise ValueError("Held-out sample IDs are not identical to saved fold")
    complete, natural = [], []
    for sid, i in index.items():
        item = dataset[i]
        record = {key: torch.as_tensor(item[key]).unsqueeze(0) for key in (
            "path_features", "tran_features", "mutation_graph_available",
            "path_local_available", "tran_local_available")}
        record["clinical_text"] = {"attention_mask": torch.as_tensor(
            item["clinical_text"]["attention_mask"]).unsqueeze(0)}
        (complete if all(available(record)) else natural).append(sid)
    return index, sorted(complete), sorted(natural)


def apply_mask(batch, present):
    # Entire modalities are made unavailable before encoding, not individual
    # mutation nodes. Grouping by pattern makes the missing graph encoder skip.
    if "P" not in present:
        batch["path_features"] = torch.zeros_like(batch["path_features"])
        batch["path_local_x"] = torch.zeros_like(batch["path_local_x"])
        batch["path_local_available"] = torch.zeros_like(batch["path_local_available"])
    if "R" not in present:
        batch["tran_features"] = torch.zeros_like(batch["tran_features"])
        batch["tran_local_x"] = torch.zeros_like(batch["tran_local_x"])
        batch["tran_local_available"] = torch.zeros_like(batch["tran_local_available"])
    if "M" not in present:
        batch["mutation_graph_x"] = torch.zeros_like(batch["mutation_graph_x"])
        batch["mutation_graph_available"] = torch.zeros_like(batch["mutation_graph_available"])
    if "C" not in present:
        for key in ("input_ids", "attention_mask", "token_type_ids"):
            batch["clinical_text"][key] = torch.zeros_like(batch["clinical_text"][key])
    return batch


def predict(model, dataset, index, assignment, device, batch_size):
    # Homogeneous groups guarantee that an absent mutation graph is not sent
    # through mutation_encoder, even in a mixed-pattern random-mask trial.
    groups = {}
    for sid, pattern in assignment.items():
        groups.setdefault(pattern, []).append(sid)
    out = {}
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model.eval()
    with torch.inference_mode():
        for pattern, ids in sorted(groups.items()):
            loader = DataLoader(Subset(dataset, [index[sid] for sid in ids]),
                                batch_size=batch_size, shuffle=False, num_workers=0)
            for batch in loader:
                batch = apply_mask(batch, pattern)
                clinical = batch["clinical_text"]
                attn = clinical["attention_mask"].to(device)
                length = max(1, int(attn.sum(dim=1).max().item()))
                kwargs = {
                    "text_input_ids": clinical["input_ids"][:, :length].to(device),
                    "text_attention_mask": attn[:, :length],
                    "text_token_type_ids": clinical["token_type_ids"][:, :length].to(device),
                    "surv_time": batch["survival_time"].to(device),
                    "surv_event": batch["survival_event"].to(device),
                    "task": "prognosis", "drop_prob": 0.0,
                }
                kwargs.update({k: batch[k].to(device, dtype=dtype) for k in base.FLOAT_KEYS})
                kwargs.update({k: batch[k].to(device, dtype=torch.long) for k in base.LONG_KEYS})
                kwargs.update({k: batch[k].to(device, dtype=torch.bool) for k in base.BOOL_KEYS})
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=True):
                    result = model(**kwargs)
                score = result[1] if isinstance(result, tuple) else result
                values = score.detach().float().cpu().reshape(-1).numpy()
                if len(values) != len(batch["sample_id"]) or not np.isfinite(values).all():
                    raise ValueError("Invalid risk output")
                out.update(zip(batch["sample_id"], values.tolist()))
    if set(out) != set(assignment):
        raise ValueError("Incomplete held-out inference")
    return out


def cindex(ids, risk, labels):
    frame = labels.loc[ids]
    return float(concordance_index(frame.survival_time.astype(float).to_numpy(),
                                   -np.array([risk[sid] for sid in ids]),
                                   frame.survival_event.astype(int).to_numpy()))


def random_assignment(ids, protocol, rate, fold, repetition):
    seed = 430000 + 10000 * fold + 1000 * (protocol == "symmetric") + int(rate * 100) * 20 + repetition
    rng = np.random.default_rng(seed)
    assignment = {}
    for sid in ids:
        keep = rng.random(4) >= rate
        if protocol == "anchor_wsi":
            keep[0] = True
        elif not keep.any():
            # Draw from the conditional distribution given >=1 present.
            while not keep.any():
                keep = rng.random(4) >= rate
        assignment[sid] = "".join(mod for mod, yes in zip(MODS, keep) if yes)
    return assignment, seed


def one_fold(args):
    cfg, trains, vals, checkpoints, raw, audit = km.context(args.config, args.cancer)
    fold = args.fold
    # Select the same complete-case cohort using the unablated data availability.
    # The model is still built from cfg, with the ablation flags unchanged.
    cohort_cfg = {**cfg, "models": dict(cfg["models"])}
    if cfg["models"].get("ablate_pathology", False):
        cohort_cfg["models"]["use_path_local"] = True
    if cfg["models"].get("ablate_transcriptome", False):
        cohort_cfg["models"]["use_tran_local"] = True
    manager = base.build_manager(cohort_cfg)
    train_ds, val_ds, *_ = manager.resplit_data(fold_idx=fold)
    train_ids, val_ids = set(trains[fold].sample_id), set(vals[fold].sample_id)
    if set(train_ds.base.df.sample_id) != train_ids or set(val_ds.base.df.sample_id) != val_ids:
        raise ValueError("Reconstructed fold differs from saved split")

    if {sid[:12] for sid in train_ids} & {sid[:12] for sid in val_ids}:
        raise ValueError("Patient leakage")
    index, complete, natural = eligibility(val_ds, val_ids)
    if len(complete) < 10 or len(complete) + len(natural) != len(val_ids):
        raise ValueError("Insufficient or unaccounted complete cases")
    model = base.build_model(cfg, fold, checkpoints[fold]).to(args.device)
    rows = []
    risk_rows = []
    full = {sid: "PRMC" for sid in complete}
    full_risk = predict(model, val_ds, index, full, args.device, args.batch_size)
    full_c = cindex(complete, full_risk, raw)
    def record(kind, setting, rep, assign, seed=None):
        risk = full_risk if assign == full else predict(model, val_ds, index, assign, args.device, args.batch_size)
        ci = cindex(complete, risk, raw)
        for sid in complete:
            risk_rows.append({"cancer": args.cancer, "fold": fold, "kind": kind,
                              "setting": setting, "rep": rep, "seed": seed,
                              "sample_id": sid, "present_modalities": assign[sid],
                              "survival_time": float(raw.loc[sid].survival_time),
                              "survival_event": int(raw.loc[sid].survival_event),
                              "risk": float(risk[sid])})
        rows.append({"cancer": args.cancer, "fold": fold, "kind": kind,
                     "setting": setting, "rep": rep, "seed": seed,
                     "n": len(complete), "events": int(raw.loc[complete].survival_event.sum()),
                     "c_index": ci, "delta_from_full": full_c - ci,
                     "realized_missing_fraction_all_four":
                     sum(4 - len(mask) for mask in assign.values()) / (4 * len(assign))})
    for combo in COMBOS:
        record("fixed", combo, 0, {sid: combo for sid in complete})
    for protocol in ("anchor_wsi", "symmetric"):
        for rate in RATES:
            for rep in range(args.repeats):
                assignment, seed = random_assignment(complete, protocol, rate, fold, rep)
                record(protocol, str(int(rate * 100)), rep, assignment, seed)
    natural_risk = predict(model, val_ds, index, {sid: "PRMC" for sid in natural},
                           args.device, args.batch_size) if natural else {}
    try:
        natural_c = cindex(natural, natural_risk, raw) if len(natural) >= 2 else None
    except ZeroDivisionError:
        natural_c = None
    out = args.output_root / args.cancer
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"fold_{fold}.csv"
    meta = out / f"fold_{fold}_audit.json"
    risk_dest = out / f"fold_{fold}_patient_risks.csv"
    if dest.exists() or meta.exists() or risk_dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}, {meta}, or {risk_dest}")
    pd.DataFrame(rows).to_csv(dest, index=False)
    pd.DataFrame(risk_rows).to_csv(risk_dest, index=False)
    meta.write_text(json.dumps({**audit, "fold": fold, "complete_case_n": len(complete),
        "complete_case_ids": complete, "natural_missing_n": len(natural),
        "natural_missing_ids": natural, "natural_missing_risk": natural_risk,
        "natural_missing_c_index": natural_c,
        "full_complete_case_c_index": full_c, "repeats": args.repeats,
        "modalities": MODS, "baseline": cfg["run_name"],
        "mutation_missing": "whole graph unavailable; grouped batches skip graph encoder"},
        indent=2, ensure_ascii=False))
    print("MISSING_MODALITY_FOLD_DONE", args.cancer, fold, len(complete), len(natural), flush=True)


def bootstrap_ci(values, rng, n_boot=2000):
    # Hierarchical resampling: folds, then mask realizations inside folds.
    by_fold = [x.c_index.to_numpy() for _, x in values.groupby("fold")]
    point = float(np.mean([x.mean() for x in by_fold]))
    draws = []
    for _ in range(n_boot):
        folds = rng.integers(0, len(by_fold), len(by_fold))
        draws.append(np.mean([rng.choice(by_fold[i], size=len(by_fold[i]), replace=True).mean()
                              for i in folds]))
    return point, *map(float, np.quantile(draws, [0.025, 0.975]))


def summarize(args):
    root = args.output_root / args.cancer
    paths = [root / f"fold_{fold}.csv" for fold in range(5)]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("All five fold CSVs required")
    audits = [json.loads((root / f"fold_{i}_audit.json").read_text()) for i in range(5)]
    cfg = yaml.safe_load(args.config.read_text())
    run_dir = str(Path(cfg["output_path"]) / cfg["run_name"])
    frames = []
    expected_keys = {("fixed", combo, 0) for combo in COMBOS} | {
        (kind, str(int(rate * 100)), rep)
        for kind in ("anchor_wsi", "symmetric")
        for rate in RATES for rep in range(args.repeats)
    }
    for fold, path in enumerate(paths):
        audit = audits[fold]
        if (audit["checkpoint_run"] != run_dir or audit["fold"] != fold
                or audit["cancer"] != args.cancer):
            raise ValueError(f"Fold {fold}: audit does not match this run")
        frame = pd.read_csv(path, dtype={"setting": str})
        if not frame.fold.eq(fold).all() or not frame.cancer.eq(args.cancer).all():
            raise ValueError(f"Fold {fold}: incorrect cohort or fold")
        if (set(zip(frame.kind, frame.setting, frame.rep)) != expected_keys
                or len(frame) != len(expected_keys) or not frame.c_index.between(0, 1).all()):
            raise ValueError(f"Fold {fold}: incomplete or invalid mask results")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(430043)
    summary = []
    for (kind, setting), group in data.groupby(["kind", "setting"], sort=False):
        point, lo, hi = bootstrap_ci(group, rng)
        summary.append({"kind": kind, "setting": setting, "c_index": point,
                        "ci_low": lo, "ci_high": hi,
                        "realized_missing_fraction_all_four": float(group.realized_missing_fraction_all_four.mean()),
                        "delta_from_full":
                        float(group.groupby("fold").delta_from_full.mean().mean())})
    table = pd.DataFrame(summary)
    table.to_csv(root / "summary.csv", index=False)
    heat = table[table.kind.eq("fixed")].set_index("setting").loc[COMBOS]
    fig, ax = plt.subplots(figsize=(9, 4))
    image = ax.imshow(heat.c_index.to_numpy()[None, :], aspect="auto", cmap="viridis")
    ax.set_xticks(range(15), COMBOS, rotation=45)
    ax.set_yticks([0], [args.cancer])
    for i, value in enumerate(heat.c_index):
        ax.text(i, 0, f"{value:.3f}", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(image, ax=ax, label="Validation OS C-index")
    fig.tight_layout()
    fig.savefig(root / "fixed_15_heatmap.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for kind, label in (("anchor_wsi", "WSI retained"), ("symmetric", "Symmetric")):
        part = table[table.kind.eq(kind)].copy()
        part["rate"] = part.setting.astype(int)
        part = part.sort_values("rate")
        ax.plot(part.rate, part.c_index, marker="o", label=label)
        ax.fill_between(part.rate.to_numpy(), part.ci_low.to_numpy(), part.ci_high.to_numpy(), alpha=.15)
    ax.set(xlabel="Nominal per-modality drop probability (%)", ylabel="Validation OS C-index")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "missing_rate_os.png", dpi=180)
    plt.close(fig)
    (root / "summary.json").write_text(json.dumps({"cancer": args.cancer,
        "ci_method": "hierarchical fold-and-mask bootstrap; does not represent patient-level uncertainty",
        "complete_case_counts": [a["complete_case_n"] for a in audits],
        "natural_missing_counts": [a["natural_missing_n"] for a in audits],
        "repeats": args.repeats, "fixed_combinations": COMBOS,
        "curve_rates": RATES, "model": cfg["run_name"]}, indent=2))
    print("MISSING_MODALITY_SUMMARY_DONE", args.cancer, root, flush=True)


def smoke(args):
    cfg, trains, vals, checkpoints, raw, audit = km.context(args.config, args.cancer)
    # Select the same complete-case cohort using the unablated data availability.
    # The model is still built from cfg, with the ablation flags unchanged.
    cohort_cfg = {**cfg, "models": dict(cfg["models"])}
    if cfg["models"].get("ablate_pathology", False):
        cohort_cfg["models"]["use_path_local"] = True
    if cfg["models"].get("ablate_transcriptome", False):
        cohort_cfg["models"]["use_tran_local"] = True
    manager = base.build_manager(cohort_cfg)
    _, dataset, *_ = manager.resplit_data(fold_idx=0)
    index, complete, natural = eligibility(dataset, set(vals[0].sample_id))
    if not complete:
        raise ValueError("No complete-case patient for smoke test")
    model = base.build_model(cfg, 0, checkpoints[0]).to(args.device)
    patient = complete[0]
    for pattern in ("PRMC", "P", "R", "M", "C"):
        predict(model, dataset, index, {patient: pattern}, args.device, 1)
        print("SMOKE_OK", args.cancer, pattern, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cancer", choices=base.CANCERS, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=range(5))
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.device = torch.device(args.device)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.repeats != 20:
        raise ValueError("This evaluation uses exactly 20 mask realizations per rate")
    if args.smoke:
        smoke(args)
        return
    if args.summary:
        summarize(args)
    else:
        one_fold(args)


if __name__ == "__main__":
    main()

