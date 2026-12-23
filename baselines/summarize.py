"""Report equal-weight five-fold C-index means and sample standard deviations.

Example
    python -m baselines.summarize --root outputs/comparison --cancer STAD \
        --models must ccl survpath --output outputs/STAD_summary.csv

Each fold contributes one observation per setting after averaging its repeats.
The SD describes variation across folds, not variation across masking repeats.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
import sys


MODELS = ("must", "ps3", "ld_cvae", "survagent", "ccl", "mcat", "survpath", "dispro")
FOLDS = range(5)
REQUIRED = set("model cancer fold seed kind setting rep n events c_index protocol variant split_id".split())


def _integer(value):
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"Expected an integer, got {value!r}")
    return int(number)


def _read_fold(path, model, cancer, fold):
    scores = {}
    identity = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not REQUIRED.issubset(fields):
            raise ValueError(f"{path}: duplicate columns or missing {sorted(REQUIRED - set(fields))}")
        for row in reader:
            try:
                if None in row or any(row[key] is None for key in REQUIRED):
                    raise ValueError("Malformed CSV row")
                values = {k: row[k].strip() for k in REQUIRED}
                if any(not values[k] for k in REQUIRED - {"rep"}):
                    raise ValueError("Only rep may be blank")
                if (values["model"], values["cancer"], _integer(values["fold"])) != (model, cancer, fold):
                    raise ValueError("Model, cancer or fold differs from the requested file")
                if values["protocol"] not in {"natural", "masks"}:
                    raise ValueError("Unrecognized evaluation protocol")
                n, events = _integer(values["n"]), _integer(values["events"])
                if n < 2 or not 0 < events <= n:
                    raise ValueError("Invalid sample or event count")
                metadata = (values["protocol"], _integer(values["seed"]), values["variant"],
                            values["split_id"], n, events)
                if identity is not None and identity != metadata:
                    raise ValueError("Inconsistent evaluation metadata within this fold")
                identity = metadata
                rep = _integer(values["rep"]) if values["rep"] else None
                key = (values["kind"], values["setting"], rep)
                if key in scores:
                    raise ValueError(f"Duplicate result for {key}")
                score = float(values["c_index"])
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"Invalid C-index for {key}")
                scores[key] = score
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    if not scores:
        raise ValueError(f"{path}: no results")
    return identity, scores


def summarize(root, cancer, models=MODELS):
    """Validate the entire comparison before returning any summary rows."""
    if not models or len(set(models)) != len(models):
        raise ValueError("Specify each model once")
    if not cancer.isalnum():
        raise ValueError("Expected a single cohort name")
    reference = {}
    expected_keys = None
    expected_run = None
    rows = []
    for model in models:
        directory = Path(root) / model / cancer
        expected = {f"fold_{fold}.csv" for fold in FOLDS}
        found = {p.name for p in directory.glob("fold_*.csv") if p.is_file()}
        if found != expected:
            raise ValueError(f"{directory}: missing {sorted(expected - found)}, unexpected {sorted(found - expected)}")
        by_setting = defaultdict(list)
        variant = None
        seen_splits = set()
        for fold in FOLDS:
            path = directory / f"fold_{fold}.csv"
            identity, scores = _read_fold(path, model, cancer, fold)
            protocol, seed, current_variant, split_id, n, events = identity
            if expected_run is None:
                expected_run = (protocol, seed)
                expected_keys = set(scores)
            if (protocol, seed) != expected_run:
                raise ValueError(f"{path}: mixed protocols or seeds")
            if variant is not None and variant != current_variant:
                raise ValueError(f"{path}: model variant changed between folds")
            variant = current_variant
            if split_id in seen_splits:
                raise ValueError(f"{path}: repeated evaluation split in different folds")
            seen_splits.add(split_id)
            if reference.setdefault(fold, (split_id, n, events)) != (split_id, n, events):
                raise ValueError(f"{path}: split ID, sample count or event count differs across methods")
            if set(scores) != expected_keys:
                raise ValueError(f"{path}: unmatched kinds, settings or repeat IDs")

            repeats = defaultdict(list)
            for (kind, setting, rep), score in scores.items():
                repeats[kind, setting].append(score)
            for key, values in repeats.items():
                if len(values) > 1 and (*key, None) in scores:
                    raise ValueError(f"{path}: missing repeat ID for {key}")
                by_setting[key].append(fmean(values))

        for (kind, setting), values in sorted(by_setting.items()):
            mean, sd = fmean(values), stdev(values)
            rows.append(dict(
                model=model, cancer=cancer, protocol=protocol, variant=variant, seed=seed,
                kind=kind, setting=setting, n_folds=len(values),
                repeats_per_fold=len(repeats[kind, setting]),
                c_index_mean=mean, c_index_sd=sd, c_index_mean_sd=f"{mean:.4f} ± {sd:.4f}",
                **{f"fold_{i}": value for i, value in enumerate(values)},
            ))
    return rows


def _write(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--cancer", required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--output", type=Path, help="Write a new CSV file. Defaults to stdout.")
    args = parser.parse_args()
    try:
        rows = summarize(args.root, args.cancer, args.models)
        if args.output is None:
            _write(rows, sys.stdout)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", newline="", encoding="utf-8") as stream:
                _write(rows, stream)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
