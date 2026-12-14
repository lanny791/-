import argparse
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from .supplement import protocol as p
from .supplement import report as metrics

JOBS = p.read(p.CODE / "jobs.json")
MEMBERS = [f"E1-m{i}" for i in p.MEMBERS]


def command(job, folder, inputs):
    spec = JOBS[job]
    mod = spec["module"]
    args = [
        sys.executable,
        "-m",
        "rehab." + mod,
        "--data9" if mod == "data9" else "--data",
        str(inputs),
    ]
    if mod in ("et", "params"):
        args += [
            "--out",
            str(folder / job / ("et_preds.npz" if mod == "et" else "params.json")),
        ]
    else:
        args += ["--out", str(folder), "--job-id", job]
    for key, value in spec["args"].items():
        if value is False:
            continue
        args.append("--" + key)
        if value is not True:
            args.append(str(value))
    return args


def score(tasks, neural=None, tree=None):
    cells = p.cells(tasks)
    for bank in [neural, tree]:
        if bank is not None:
            p.require(set(bank) == set(cells), "incomplete prediction coverage")
    p.require(neural is not None or tree is not None, "no predictions")
    result = {}
    for name, t in tasks.items():
        folds = []
        for k, test in enumerate(t.test):
            idx = (name, k)
            metrics_fold = metrics.metric(
                t,
                k,
                neural[idx] if neural is not None else None,
                tree[idx] if tree is not None else None,
            )
            folds.append(
                dict(
                    fold=k,
                    n=int(test.sum()),
                    **{f: metrics.average([v]) for f, v in metrics_fold.items()},
                )
            )
        result[name] = dict(
            n_folds=len(folds),
            fold_protocol="A_341",
            folds=folds,
            **{
                field: metrics.average(row[field] for row in folds)
                for field in metrics_fold
            },
        )
    return result


def aggregate(rows):
    values = defaultdict(list)
    for name, item in rows.items():
        for metric in ("acc", "ba", "auc", "mae"):
            if metric not in item:
                continue
            dataset = name.split("_")[0]
            values[dataset, metric].append(item[metric])
            if metric != "mae":
                values["39_tasks", metric].append(item[metric])
                if dataset != "KINECAL":
                    values["35_without_KINECAL", metric].append(item[metric])
                if dataset != "SPHERE":
                    values["38_without_SPHERE", metric].append(item[metric])
    return [
        dict(
            scope=s,
            metric=f,
            tasks=len(xs),
            valid_tasks=sum(x is not None for x in xs),
            value=metrics.average(xs),
        )
        for (s, f), xs in sorted(values.items())
    ]


def write_scores(out, table):
    p.atomic(out / "per_task_final.json", dict(tasks=table))
    metrics.csvfile(out, "means.csv", aggregate(table))


def assess_job(job, folder, tasks):
    mod = JOBS[job]["module"]
    if mod not in ("train", "et"):
        return
    is_tree = mod == "et"
    path = folder / ("et_preds.npz" if is_tree else "preds.npz")
    if job == "E3-head_task":
        from copy import copy

        tasks = {n: copy(t) for n, t in tasks.items()}
        for t in tasks.values():
            t.width = t.c
    z = metrics.fetch(path, p.cells(tasks), tasks, "P1" if is_tree else "P0")
    write_scores(folder, score(tasks, tree=z) if is_tree else score(tasks, neural=z))


def combine(tasks, base, folder, fp):
    inputs = {}

    def get(name):
        is_tree = name == "E2-et"
        file = base / name / ("et_preds.npz" if is_tree else "preds.npz")
        meta = p.read(
            file.with_suffix(".meta.json") if is_tree else file.parent / "run.meta.json"
        )
        p.require(
            meta["job_id"] == name
            and meta["times"]["rc"] == 0
            and meta["data"]["data_fingerprint"] == fp,
            name + " provenance",
        )
        if not is_tree:
            p.require(meta["folds"]["fold_fingerprint"] == p.FF, name + " fold hash")
        md5 = p.digest(file, "md5")
        p.require(
            any(
                Path(v["path"]).name == file.name and v["md5"] == md5
                for v in meta["outputs"]
            ),
            name + " checksum",
        )
        inputs[name] = p.digest(file)
        return metrics.fetch(file, p.cells(tasks), tasks, "P1" if is_tree else "P0")

    net = metrics.ensemble([get(name) for name in MEMBERS], p.cells(tasks))
    tree = get("E2-et")
    table = score(tasks, net, tree)
    folder.mkdir()
    write_scores(folder, table)
    metrics.csvfile(folder, "neural_means.csv", aggregate(score(tasks, net)))
    p.atomic(
        folder / "run.meta.json",
        dict(job_id="S2", inputs=inputs, folds=p.FF, data=fp, neural_weight=0.5),
    )


def execute(job, tasks, fp):
    dst = p.REF / job
    if dst.exists():
        raise FileExistsError(f"{dst} exists. Choose a fresh REHAB_OUTPUT directory.")
    p.REF.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=p.REF) as work:
        folder = Path(work) / job
        if job == "S2":
            combine(tasks, p.REF, folder, fp)
        else:
            inputs = p.DATA
            if JOBS[job]["module"] == "data9":
                extra = Path(
                    os.environ.get("REHAB_EXTRA", p.PROJECT / "data" / "rehab24")
                ).resolve()
                files = [
                    f
                    for f in extra.glob("REHAB_clf_bn_E*.*")
                    if f.suffix in (".npz", ".json")
                ]
                p.require(
                    {f.name for f in files}
                    == {
                        f"REHAB_clf_bn_E{i}.{ext}"
                        for i in range(1, 7)
                        for ext in ("npz", "json")
                    },
                    "missing REHAB24-6 inputs",
                )
                inputs = Path(work) / "combined"
                inputs.mkdir()
                import shutil

                for f in [*p.DATA.glob("*.npz"), *p.DATA.glob("*.json"), *files]:
                    shutil.copyfile(f, inputs / f.name)
            subprocess.run(
                command(job, Path(work), inputs),
                env=dict(
                    os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8"
                ),
                check=True,
            )
            assess_job(job, folder, tasks)
        folder.rename(dst)
    print("Saved", dst)


def main():
    parser = argparse.ArgumentParser(
        description="Cross-dataset exercise quality assessment"
    )
    parser.add_argument(
        "action", choices=["list", "check", "run", "ensemble", "verify"]
    )
    parser.add_argument("jobs", nargs="*", metavar="JOB")
    args = parser.parse_args()
    if args.action == "list":
        print(*JOBS, sep="\n")
        return
    if args.action == "run" and (
        not args.jobs
        or not set(args.jobs) <= set(JOBS)
        or len(set(args.jobs)) != len(args.jobs)
    ):
        parser.error("Specify unique job names from python -m rehab list")
    if args.action != "run" and args.jobs:
        parser.error("Use run to select jobs")
    tasks = p.load_tasks()
    fp = p.verify_dataset(tasks)
    print(len(tasks), "tasks", len(p.cells(tasks)), "task-fold pairs", fp, flush=True)
    if args.action == "check":
        return
    if args.action == "verify":
        p.verify_inputs(tasks)
        metrics.baseline(tasks)
        print("Verified predictions, splits and scores")
        return
    for name in args.jobs if args.action == "run" else ["S2"]:
        execute(name, tasks, fp)


if __name__ == "__main__":
    main()
