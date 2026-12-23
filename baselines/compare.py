"""Eight survival comparators using MedGraph-jepa folds. See COMPARISON.md."""

from __future__ import annotations

import argparse
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from lifelines.utils import concordance_index
from sklearn.model_selection import GroupShuffleSplit

from . import run as shared
from .ccl import CCL
from .dispro import DisPro
from .ld_cvae import LDCVAE
from .models import MCATAdapted
from .must import MUST
from .ps3 import PS3
from .survpath import SurvPath

NEURAL = {
    "must": MUST, "ps3": PS3, "ld_cvae": LDCVAE, "mcat": MCATAdapted,
    "ccl": CCL, "survpath": SurvPath, "dispro": DisPro,
}
METHODS = (*NEURAL, "survagent")
GROUP = ["kind", "setting", "rep"]


def fold_data(args, fold):
    path = args.config or Path("configs") / f"{args.cancer}_full.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    named_cohort = str(cfg.get("run_name", "")).split("_")[0].upper()
    if named_cohort in shared.base.CANCERS and named_cohort != args.cancer:
        raise ValueError("Configuration cohort differs from --cancer")
    if int(cfg["num_folds"]) != 5:
        raise ValueError("Expected a five-fold OS configuration")
    models = cfg["models"]
    if (not models.get("use_path_local") or not models.get("use_tran_local")
            or models.get("tran_dim") != 643
            or any(models.get("ablate_" + k) for k in ("pathology", "transcriptome"))):
        raise ValueError("Use a full configuration with both local graphs and 643 global RNA features")
    raw = pd.read_csv(cfg["data"]["csv_path"], dtype={"sample_id": str}).set_index(
        "sample_id", verify_integrity=True
    )
    if raw.index.hasnans or not raw.survival_event.isin([0, 1]).all():
        raise ValueError("Missing sample ID or non-binary survival event")
    if not np.isfinite(raw.survival_time).all() or (raw.survival_time < 0).any():
        raise ValueError("Survival times must be finite and nonnegative")
    train_ds, test_ds, *_ = shared.base.build_manager(cfg).resplit_data(fold_idx=fold)
    train_ids, test_ids = [ds.base.df.sample_id.astype(str).tolist() for ds in (train_ds, test_ds)]
    if {i[:12] for i in train_ids} & {i[:12] for i in test_ids}:
        raise ValueError("Overlapping patient groups across the outer split")
    for key in ("mutation_graph_root", "tran_local_graph_dir"):
        metadata = Path(cfg["data"][key]) / f"fold_{fold}" / "_graph_metadata.pt"
        panel_ids = torch.load(metadata, map_location="cpu", weights_only=False).get("train_sample_ids")
        if panel_ids is None:
            warnings.warn(f"Cannot verify panel training membership for {key}, fold {fold}")
        elif set(map(str, panel_ids)) != set(train_ids):
            raise ValueError(f"{key} was built using different training samples in fold {fold}")
    if args.saved_splits:
        train_csv, test_csv = shared.base.read_folds(args.saved_splits, 5)
        train_ids, test_ids = train_csv[fold].sample_id, test_csv[fold].sample_id
    train = shared.load_dataset(train_ds, train_ids, raw, use_tokens=True)
    test = shared.load_dataset(test_ds, test_ids, raw, use_tokens=True)
    if not train or not test:
        raise ValueError("Empty outer split")
    return train, test


def pattern(row):
    return "".join(k for k, present in zip(shared.MODS, row[3]) if present)


def evaluation_plan(args, fold, test):
    """Use real availability by default. Optional masks contain no imported risks."""
    if args.mask_dir is None:
        return test, pd.DataFrame([
            dict(kind="natural", setting="available", rep=0,
                 sample_id=row[0], present_modalities=pattern(row)) for row in test
        ])
    source = args.mask_dir
    audit = json.loads((source / f"fold_{fold}_audit.json").read_text())
    if (audit["cancer"], audit["fold"], audit["modalities"]) != (args.cancer, fold, shared.MODS):
        raise ValueError("Mask audit does not match this experiment")
    test = [row for row in test if all(row[3])]
    expected = {row[0] for row in test}
    if not expected or expected != set(audit["complete_case_ids"]):
        raise ValueError("Complete-case evaluation set differs from the audit")
    plan = pd.read_csv(
        source / f"fold_{fold}_patient_risks.csv",
        usecols=["cancer", "fold", *GROUP, "sample_id", "present_modalities"],
        dtype={"setting": str, "sample_id": str},
    )
    if (plan.isnull().any().any() or not plan.fold.eq(fold).all()
            or not plan.cancer.eq(args.cancer).all()
            or not plan.present_modalities.isin(shared.COMBOS).all()
            or not plan.kind.isin(["fixed", "symmetric", "anchor_wsi"]).all()):
        raise ValueError("Invalid mask assignments")
    fixed = plan[plan.kind == "fixed"]
    if (set(fixed.setting) != set(shared.COMBOS) or not fixed.rep.eq(0).all()
            or not fixed.setting.eq(fixed.present_modalities).all()):
        raise ValueError("Expected the 15 original fixed patterns")
    for _, rows in plan.groupby(GROUP):
        if set(rows.sample_id) != expected or not rows.sample_id.is_unique:
            raise ValueError("Incomplete or duplicated per-patient assignment")
    return test, plan


def fingerprint(train, plan):
    # Persist a digest instead of the sample IDs or expert files.
    digest = sha256()
    for sid in sorted(row[0] for row in train):
        digest.update(f"train/{sid}\n".encode())
    keys = [*GROUP, "sample_id", "present_modalities"]
    digest.update(plan[keys].sort_values(keys).to_csv(index=False).encode())
    return digest.hexdigest()


def gradient_step(loss, model, optimizer):
    if loss.ndim or not torch.isfinite(loss):
        raise ValueError("Invalid training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()


def fit(args, fold, train, test):
    """Inner validation selects epochs. All test outcomes stay outside fitting."""
    seed = args.seed + fold
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    event = torch.tensor([r[5] for r in train], dtype=torch.float32)
    time = torch.tensor([r[4] for r in train], dtype=torch.float32)
    split = GroupShuffleSplit(n_splits=32, test_size=0.2, random_state=430043 + fold)
    for inner, valid in split.split(np.arange(len(train)), groups=[r[0][:12] for r in train]):
        if event[inner].sum() and event[valid].sum():
            break
    else:
        raise ValueError("Cannot construct an inner validation split with observed events")
    avail = np.asarray([r[3] for r in train + test], dtype=bool)
    features = shared.prepare(train + test, inner, avail)
    if features[1].shape[1] <= 643:
        raise ValueError("Missing local RNA pathway scores")
    device = torch.device(args.device)
    dims = [t.shape[1] for t in features]
    kwargs = {"biobert_path": args.biobert} if args.model == "dispro" else {}
    model = NEURAL[args.model](dims, **kwargs).to(device)
    tx = [t[inner].to(device) for t in features]
    vx = [t[valid].to(device) for t in features]
    observed = torch.as_tensor(avail, device=device, dtype=torch.float32)
    t, e = time[inner].to(device), event[inner].to(device)
    vt, ve = time[valid].to(device), event[valid].to(device)

    def optimizer():
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=args.lr, weight_decay=0.01)

    if args.model == "dispro":
        warm = optimizer()
        model.train()
        for _ in range(args.prompt_epochs):
            gradient_step(model.unipro_loss(tx, observed[inner], t, e), model, warm)
        model.zero_grad(set_to_none=True)
        model.freeze_prompts()
        del warm
    opt = optimizer()
    best, epoch_at_best, state = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        present = torch.as_tensor(shared.masks(avail[inner], args.drop_rate, rng),
                                  device=device, dtype=torch.float32)
        supervision = {} if args.model == "mcat" else {"time": t, "event": e}
        risk, auxiliary, extra = model(tx, present, **supervision)
        if risk.shape != t.shape:
            raise ValueError("Expected one risk per patient")
        gradient_step(shared.cox(risk, t, e) + auxiliary + extra, model, opt)
        model.eval()
        with torch.no_grad():
            score = float(shared.cox(model(vx, observed[valid])[0], vt, ve))
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        if score < best - 1e-5:
            best, epoch_at_best = score, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - epoch_at_best >= args.patience:
            break
    model.load_state_dict(state)
    return model.eval(), features, epoch_at_best, inner


@torch.inference_mode()
def neural_risks(model, features, test, plan, device):
    """Cache only the patterns requested for each patient."""
    index = {row[0]: i for i, row in enumerate(test)}
    pairs = plan[["sample_id", "present_modalities"]].drop_duplicates()
    risks = {}
    for key, group in pairs.groupby("present_modalities"):
        pos = [index[s] for s in group.sample_id]
        x = [z[-len(test):][pos].to(device) for z in features]
        mask = torch.tensor([[float(k in key) for k in shared.MODS]], device=device)
        risk = model(x, mask.expand(len(pos), -1))[0]
        if risk.shape != (len(pos),) or not torch.isfinite(risk).all():
            raise ValueError("Invalid held-out risks")
        risks.update({(sid, key): value for sid, value in zip(group.sample_id, risk.tolist())})
    return risks


def metrics(test, plan, risks):
    labels = {r[0]: (r[4], r[5]) for r in test}
    rows = []
    for (kind, setting, rep), group in plan.groupby(GROUP):
        time, event = zip(*(labels[s] for s in group.sample_id))
        scores = np.array([risks[s, k] for s, k in zip(group.sample_id, group.present_modalities)])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite predictions")
        value = concordance_index(time, -scores, event)
        rows.append(dict(kind=kind, setting=setting, rep=rep, n=len(group), events=sum(event),
                         c_index=value, realized_missing_fraction_all_four=
                         1 - group.present_modalities.str.len().mean() / 4))
    return pd.DataFrame(rows)


def expert_strata(args, fold, train, test, plan):
    """Fit local experts sequentially. Calibrate each pattern on training cases only."""
    strata = {}
    for name in ("mcat", "ccl", "survpath"):
        settings = copy(args)
        settings.model = name
        model, features, _, inner = fit(settings, fold, train, test)
        scores = neural_risks(model, features, test, plan, args.device)
        rows = [train[i] for i in inner]
        inputs = [v[inner] for v in features]
        # The reference risk for a given pattern uses the exact same modalities.
        # No held-out risks or follow-up times enter the cut points.
        reference = pd.DataFrame([
            (r[0], key) for key in plan.present_modalities.unique()
            for r in rows if set(key).issubset(pattern(r))
        ], columns=["sample_id", "present_modalities"])
        calibration = neural_risks(model, inputs, rows, reference, args.device)
        bounds = {}
        for key in plan.present_modalities.unique():
            values = [v for (_, k), v in calibration.items() if k == key]
            if len(values) < 4:
                raise ValueError("Too few training references to estimate expert quartiles")
            bounds[key] = np.quantile(values, [0.25, 0.50, 0.75])
        strata[name] = {
            (sid, k): 3 - int(np.searchsorted(bounds[k], risk, side="right"))
            for (sid, k), risk in scores.items()
        }
        del model, features, inputs
    return strata


def run_fold(args, fold):
    dest = args.output_root / args.model / args.cancer / f"fold_{fold}.csv"
    if dest.exists():
        raise FileExistsError(dest)
    train, test = fold_data(args, fold)
    test, plan = evaluation_plan(args, fold, test)
    if args.model == "survagent":
        from .survagent import load_reports, predict
        records = load_reports(args.agent_cases, fold, train, plan)
        strata = expert_strata(args, fold, train, test, plan)
        risks = predict(args, fold, train, plan, records, strata)
        epoch, variant = 0, f"local-agent-{args.agent_model.name}-{args.time_unit}"
    else:
        model, features, epoch, _ = fit(args, fold, train, test)
        risks = neural_risks(model, features, test, plan, args.device)
        variant = "four-input-cox"
        if args.model == "dispro":
            variant += "-biobert" if args.biobert else "-soft-prompt"
    scores = metrics(test, plan, risks)
    scores = scores.assign(model=args.model, cancer=args.cancer, fold=fold, seed=args.seed,
                           protocol="masks" if args.mask_dir else "natural", variant=variant,
                           split_id=fingerprint(train, plan), best_epoch=epoch,
                           drop_rate=args.drop_rate, lr=args.lr, epochs=args.epochs,
                           patience=args.patience,
                           prompt_epochs=args.prompt_epochs if args.model == "dispro" else 0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(dest, index=False, mode="x")
    print(f"Saved {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=METHODS, required=True)
    parser.add_argument("--cancer", choices=shared.base.CANCERS, default="STAD")
    parser.add_argument("--fold", choices=["all", *map(str, range(5))], default="0")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--saved-splits", type=Path)
    parser.add_argument("--mask-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=430043)
    parser.add_argument("--drop-rate", type=float, default=0.05)
    parser.add_argument("--prompt-epochs", type=int, default=10)
    parser.add_argument("--biobert", type=Path)
    parser.add_argument("--agent-model", type=Path)
    parser.add_argument("--agent-cases", type=Path)
    parser.add_argument("--time-unit", choices=["days", "months", "years"])
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.prompt_epochs) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Use positive epoch counts, patience and learning rate")
    if not 0 <= args.drop_rate <= 1 or args.seed < 0:
        parser.error("Check dropout and random seed")
    if args.biobert and (args.model != "dispro" or not args.biobert.is_dir()):
        parser.error("--biobert requires DisPro and a local model directory")
    if args.model == "survagent":
        if not args.time_unit or not all(x and x.is_dir() for x in (args.agent_model, args.agent_cases)):
            parser.error("SurvAgent needs --time-unit and local --agent-model and --agent-cases directories")
    elif args.agent_model or args.agent_cases or args.time_unit:
        parser.error("Agent options apply only to survagent")
    torch.set_num_threads(4)
    for fold in range(5) if args.fold == "all" else [int(args.fold)]:
        run_fold(args, fold)


if __name__ == "__main__":
    main()
