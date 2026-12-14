import argparse
import csv
import math
from fractions import Fraction
from pathlib import Path

from .stats import holm, sign_p
from .supplement import protocol as p
from .supplement.report import csvfile

MODELS = (
    "FCN",
    "MotionGRU",
    "LITEMV",
    "H-Inception",
    "ConvTran",
    "ConvLSTM",
    "VanTran",
    "DisjointCNN",
    "STGCN",
)


def read_baselines(path, cells):
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            cell = row["dataset"], int(row["fold"])
            p.require(cell not in values, f"Duplicate row {cell}")
            values[cell] = {model: float(row[model]) for model in MODELS}
            p.require(
                all(0 <= x <= 1 for x in values[cell].values()), f"Invalid score {cell}"
            )
    p.require(values.keys() == cells, "Baseline fold inventory")
    return values


def compare(tasks, folder):
    tasks = {n: t for n, t in tasks.items() if "acc" in t}
    matched = {t for t in tasks if t.split("_")[0] not in {"IRDS", "KIMORE"}}
    p.require(len(tasks) == 39 and len(matched) == 25, "Classification task inventory")
    cells = {}
    for name, task in tasks.items():
        p.require(task["fold_protocol"] == "A_341", name)
        for fold in task["folds"]:
            key = name, fold["fold"]
            p.require(key not in cells and fold["n"] > 0, f"Invalid fold {key}")
            cells[key] = fold
        p.require(
            {k for t, k in cells if t == name} == set(range(task["n_folds"])), name
        )
    summary, details = [], []
    for metric, filename in (
        ("acc", "accuracy_ensemble.csv"),
        ("ba", "balanced_accuracy_ensemble.csv"),
    ):
        refs = read_baselines(folder / filename, cells.keys())
        for scope, names in (("paired_25", matched), ("descriptive_39", set(tasks))):
            paired = scope == "paired_25"
            rows = []
            for model in MODELS:
                deltas = []
                for name in sorted(names):
                    diffs = []
                    use_counts = metric == "acc" and name in matched
                    for k in range(tasks[name]["n_folds"]):
                        fold = cells[name, k]
                        value = fold[metric]
                        ref = refs[name, k][model]
                        if use_counts:
                            n = fold["n"]
                            for score in (value, ref):
                                p.require(
                                    abs(score * n - round(score * n)) < 1e-6,
                                    f"Test count mismatch {name} {k}",
                                )
                            diffs.append(Fraction(round(value * n) - round(ref * n), n))
                        else:
                            diffs.append(value - ref)
                    delta = (
                        float(sum(diffs) / len(diffs))
                        if use_counts
                        else math.fsum(diffs) / len(diffs)
                    )
                    deltas.append(delta)
                    details.append(
                        dict(
                            metric=metric,
                            scope=scope,
                            model=model,
                            task=name,
                            delta=delta,
                        )
                    )
                wins = sum(d >= 1e-9 for d in deltas)
                losses = sum(d <= -1e-9 for d in deltas)
                rows.append(
                    dict(
                        metric=metric,
                        scope=scope,
                        model=model,
                        delta=math.fsum(deltas) / len(names),
                        win=wins,
                        tie=len(names) - wins - losses,
                        loss=losses,
                        p_raw=sign_p(wins, losses) if paired else None,
                        p_holm=None,
                    )
                )
            if paired:
                for row, adj in zip(rows, holm([r["p_raw"] for r in rows])):
                    row["p_holm"] = adj
            summary.extend(rows)
    return summary, details


def main():
    parser = argparse.ArgumentParser(
        description="Compare task means with published classification baselines"
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--scores", type=Path, default=p.REF / "S2" / "per_task_final.json"
    )
    parser.add_argument("--out", type=Path, default=p.OUTPUT / "benchmark")
    args = parser.parse_args()
    summary, details = compare(p.read(args.scores)["tasks"], args.folder)
    args.out.mkdir(parents=True, exist_ok=False)
    csvfile(args.out, "comparisons.csv", summary)
    csvfile(args.out, "task_differences.csv", details)


if __name__ == "__main__":
    main()
