"""Train one four-modality baseline and evaluate the saved held-out masks."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifelines.utils import concordance_index
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import functional as F

from scripts import evaluate_v8_3_km_os as km
from scripts import evaluate_v8_3_subtypes as base
from scripts.evaluate_v8_3_missing_modalities import COMBOS, MODS, available

from . import models


MODELS = {
    "concat": models.Concat,
    "shaspec": models.ShaSpecSurvival,
    "m3care": models.M3CareSurvival,
    "cnn": models.ConcatVectorCNN,
    "transformer": models.ConcatVectorTransformer,
    "mcat": models.MCATAdapted,
    "healnet": models.HealNetAdapted,
}


def pathology(item, use_tokens):
    local = item["path_local_x"].float()
    glob = item["path_features"].float().flatten()
    if not use_tokens:
        return torch.cat([glob, local.mean(dim=0)])
    local = local.reshape(-1, local.shape[-1])
    pooled = F.adaptive_avg_pool1d(local.T.unsqueeze(0), 8).squeeze(0).T
    glob = F.adaptive_avg_pool1d(glob.reshape(1, 1, -1), local.shape[1])
    return torch.cat([glob.reshape(1, -1), pooled], dim=0).flatten()


def load_dataset(dataset, expected, raw, use_tokens):
    ids = dataset.base.df.sample_id.astype(str).tolist()
    if set(ids) != set(expected) or len(ids) != len(set(ids)):
        raise ValueError("Reconstructed split differs from the saved split")
    rows = []
    for index, sid in enumerate(ids):
        item = dataset[index]
        label = raw.loc[sid]
        time, event = float(label.survival_time), int(label.survival_event)
        # Discard the dataset's small time jitter when computing survival metrics.
        if not (-1e-9 <= float(item["survival_time"]) - time < 0.010001) or int(item["survival_event"]) != event:
            raise ValueError("Unexpected label transformation")
        observed = available(item)
        if not any(observed):
            raise ValueError("All modalities naturally missing")
        p = pathology(item, use_tokens)
        r = torch.cat([item["tran_features"].flatten(), item["tran_local_x"].flatten()])
        m = item["mutation_graph_x"].flatten()
        text = item["clinical_text"]
        tokens = text["input_ids"][text["attention_mask"].bool()]
        doc = " ".join(f"t{int(v)}" for v in tokens)
        rows.append((sid, [p.numpy(), r.numpy(), m.numpy()], doc, observed, time, event))
    return rows


def prepare(rows, inner, avail):
    docs = [row[2] for row in rows]
    vectorizer = TfidfVectorizer(max_features=1024, dtype=np.float32)
    vectorizer.fit([docs[i] for i in inner])
    raw = [np.stack([v[1][j] for v in rows]).astype(np.float32) for j in range(3)]
    raw.append(vectorizer.transform(docs).toarray())
    features = []
    for j, x in enumerate(raw):
        known = inner[avail[inner, j]]
        if len(known) < 2:
            raise ValueError("Insufficient observed training examples")
        mean, sd = x[known].mean(0), x[known].std(0)
        sd[sd < 1e-5] = 1
        z = np.clip((x - mean) / sd, -5, 5)
        z[~avail[:, j]] = 0
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite inputs")
        features.append(torch.from_numpy(z))
    return features


def masks(avail, rate, rng):
    keep = avail & (rng.random(avail.shape) >= np.array([rate * 1.2, rate, rate, rate]))
    for i in np.where(~keep.any(axis=1))[0]:
        keep[i, rng.choice(np.flatnonzero(avail[i]))] = True
    return keep


def cox(risk, time, event):
    # Breslow ties. Every sample still at risk enters the denominator.
    allowed = time[None, :] >= time[:, None]
    logden = torch.logsumexp(risk[None, :].expand(len(time), -1).masked_fill(~allowed, -torch.inf), dim=1)
    return ((logden - risk) * event).sum() / event.sum().clamp_min(1)


def fit(args, train, features, avail, inner, valid):
    device = torch.device(args.device)
    seed = args.seed + args.fold
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tx = [z[inner].to(device) for z in features]
    vx = [z[valid].to(device) for z in features]
    time = torch.tensor([v[4] for v in train])
    event = torch.tensor([v[5] for v in train], dtype=torch.float32)
    if not event[inner].sum() or not event[valid].sum():
        raise ValueError("Both inner splits must contain events for Cox fitting")
    tlabels = time[inner].to(device), event[inner].to(device)
    vlabels = time[valid].to(device), event[valid].to(device)

    def as_mask(array):
        return torch.tensor(array, dtype=torch.float32, device=device)

    rate = args.validation_rate
    if rate is None:
        rate = 0.5 if args.model in {"concat", "shaspec", "m3care"} else 0.05
    observed = as_mask(avail[valid])
    corrupted = as_mask(masks(avail[valid], rate, np.random.default_rng(540043 + args.fold)))
    dims = [z.shape[1] for z in features]
    if args.model == "m3care":
        pos = np.random.default_rng(seed + 711).choice(len(inner), size=min(96, len(inner)), replace=False)
        model = models.M3CareSurvival(dims, [v[pos] for v in tx], as_mask(avail[inner][pos]), pos)
    else:
        model = MODELS[args.model](dims)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    best, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        risk, dao, dco = model(tx, as_mask(masks(avail[inner], 0.05, rng)))
        loss = cox(risk, *tlabels) + 0.1 * dao + 0.02 * dco
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            natural = cox(model(vx, observed)[0], *vlabels)
            masked = cox(model(vx, corrupted)[0], *vlabels)
            metric = float((natural + masked) / 2)
        if not np.isfinite(metric):
            raise ValueError("Nonfinite validation loss")
        if metric < best - 1e-5:
            best, best_state, best_epoch = metric, copy.deepcopy(model.state_dict()), epoch
        if epoch % 5 == 0:
            print(f"Epoch {epoch}  validation Cox loss {metric:.6f}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, rate


@torch.no_grad()
def evaluate(model, features, test, assignments, device):
    positions = {row[0]: i for i, row in enumerate(test)}
    inputs = [z[-len(test):].to(device) for z in features]
    risks = {}
    for pattern in COMBOS:
        mask = torch.tensor([[float(k in pattern) for k in MODS]] * len(test), device=device)
        risks[pattern] = model(inputs, mask)[0].cpu().numpy()
        if not np.isfinite(risks[pattern]).all():
            raise ValueError("Nonfinite risk")
    metrics = []
    for (kind, setting, rep), group in assignments.groupby(["kind", "setting", "rep"], dropna=False):
        if set(group.sample_id) != set(positions) or not group.sample_id.is_unique:
            raise ValueError("Mask assignments differ from the complete-case cohort")
        idx = [positions[sid] for sid in group.sample_id]
        pred = [risks[p][i] for p, i in zip(group.present_modalities, idx)]
        times = [test[i][4] for i in idx]
        events = [test[i][5] for i in idx]
        try:
            score = concordance_index(times, -np.asarray(pred), events)
        except ZeroDivisionError:
            score = np.nan
        metrics.append(dict(kind=kind, setting=setting, rep=rep, n=len(group), events=sum(events),
                            c_index=score, realized_missing_fraction_all_four=1 - group.present_modalities.str.len().mean() / 4))
    return pd.DataFrame(metrics)


def run(args):
    fold = args.fold
    config = args.config or Path("configs") / f"{args.cancer}_full.yaml"
    source = args.mask_dir or Path("outputs/evaluation/full/missing") / args.cancer
    dest = args.output_root / args.model / args.cancer / f"fold_{fold}.csv"
    if dest.exists():
        raise FileExistsError(dest)
    audit = json.loads((source / f"fold_{fold}_audit.json").read_text())
    if audit["fold"] != fold or audit["cancer"] != args.cancer or audit["modalities"] != MODS:
        raise ValueError("Mask source differs from the requested fold or cohort")
    assignments = pd.read_csv(source / f"fold_{fold}_patient_risks.csv",
                              usecols=["kind", "setting", "rep", "sample_id", "present_modalities"],
                              dtype={"setting": str, "sample_id": str})
    if set(assignments.query("kind == 'fixed'").setting) != set(COMBOS):
        raise ValueError("Expected all 15 fixed patterns")
    cfg, trains, vals, _, raw, _ = km.context(config, args.cancer)
    tr, te, *_ = base.build_manager(cfg).resplit_data(fold_idx=fold)
    use_tokens = args.model in {"mcat", "healnet"}
    train = load_dataset(tr, trains[fold].sample_id, raw, use_tokens)
    test = load_dataset(te, vals[fold].sample_id, raw, use_tokens)
    if {a[0][:12] for a in train} & {a[0][:12] for a in test}:
        raise ValueError("Train and test patients overlap")
    test = [row for row in test if all(row[3])]
    if not test or {row[0] for row in test} != set(audit["complete_case_ids"]):
        raise ValueError("Complete cases differ from the mask source")
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=430043 + fold)
    inner, valid = next(split.split(np.arange(len(train)), groups=[v[0][:12] for v in train]))
    avail = np.stack([v[3] for v in train + test])
    features = prepare(train + test, inner, avail)
    model, epoch, rate = fit(args, train, features, avail, inner, valid)
    scores = evaluate(model, features, test, assignments, args.device)
    scores = scores.assign(model=args.model, cancer=args.cancer, fold=fold, best_epoch=epoch,
                           seed=args.seed, validation_rate=rate)
    dest.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(dest, index=False, mode="x")
    print(f"Saved {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--cancer", choices=base.CANCERS, default="STAD")
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mask-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/baselines"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=430043)
    parser.add_argument("--validation-rate", type=float)
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1:
        parser.error("Epochs and patience must be positive")
    if args.validation_rate is not None and not 0 <= args.validation_rate <= 1:
        parser.error("Validation rate must lie between 0 and 1")
    torch.set_num_threads(4)
    run(args)
