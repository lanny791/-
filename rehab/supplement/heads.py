import argparse
import copy
import random
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import experiments, protocol as p, report
from .protocol import require

ARMS = ("group", "task", "A", "B", "C")
SEEDS = (0, 2, 4)


def routing(tasks):
    original = {t: p.group(t) for t in tasks}
    groups = list(dict.fromkeys(original.values()))
    widths = {g: max(tasks[t].c for t in tasks if original[t] == g) for g in groups}
    require(len(groups) == 12 and sum(widths.values()) == 26, "head dimensions")
    maps = {"group": original, "task": {t: t for t in tasks}}
    for i, arm in enumerate("ABC"):
        rng = random.Random(61031 + i)
        mapping = {}
        for c in sorted({a.c for a in tasks.values()}):
            names = [t for t, a in tasks.items() if a.c == c]
            slots = [original[t] for t in names]
            require(c != 4 or len(set(slots)) > 1, "cannot permute four-class heads")
            while True:
                rng.shuffle(slots)
                if c != 4 or any(original[t] != g for t, g in zip(names, slots)):
                    break
            mapping.update(zip(names, slots))
        require(Counter(mapping.values()) == Counter(original.values()), "group sizes")
        require(
            all(
                max(tasks[t].c for t in mapping if mapping[t] == g) == widths[g]
                for g in groups
            ),
            "capacity",
        )
        maps[arm] = mapping
    require(
        len(
            {
                frozenset(frozenset(t for t in m if m[t] == g) for g in groups)
                for k, m in maps.items()
                if k != "task"
            }
        )
        == 4,
        "duplicate allocation",
    )
    return maps, widths


def spec(tasks, arm):
    maps, widths = routing(tasks)
    ts = {t: copy.copy(a) for t, a in tasks.items()}
    for t, a in ts.items():
        a.width = a.c if arm == "task" else widths[maps[arm][t]]
    return ts


def jobs():
    return [
        (a, s, k)
        for k in range(8)
        for s in SEEDS
        for a in ARMS[1:]
        if (a, s) != ("task", 0)
    ]


def config(arm, seed):
    cfg = p.config(1, seed // 2)
    require(cfg["seed"] == seed and cfg["epochs"] == 120, "M1 configuration")
    cfg["head"] = "task" if arm == "task" else "group"
    return cfg


def references(tasks, supplement):
    for arm, name in [("group", "E1-m1"), ("task", "E3-head_task")]:
        path, meta = p.archived(name)
        info = p.read(meta)
        cfg = info["config"]["effective_config"]
        require(
            info["job_id"] == name
            and info["times"]["rc"] == 0
            and all(cfg[k] == v for k, v in config(arm, 0).items()),
            name,
        )
        digest = p.digest(path, "md5")
        require(
            any(
                x["md5"] == digest and Path(x["path"]).name == path.name
                for x in info["outputs"]
            ),
            name + " checksum",
        )
        yield arm, 0, None, path
    for seed in SEEDS[1:]:
        for k in range(8):
            name = f"P0-r{seed//2}-all-m1-f{k}"
            folder = supplement / "jobs" / name
            path = folder / "predictions.npz"
            receipt = p.read(folder / "complete.json")
            require(
                receipt["sha256"] == p.digest(path)
                and receipt["job"]["id"] == name
                and receipt["job"]["config"] == config("group", seed),
                name,
            )
            yield "group", seed, k, path


def run(tasks, folder):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from .. import train

    require(torch.cuda.is_available(), "A CUDA device is required for training")
    maps, _ = routing(tasks)
    folder.mkdir(parents=True, exist_ok=True)
    for arm, seed, k in jobs():
        path = folder / f"{arm}-{seed}-{k}.npz"
        if path.exists():
            rec = check_job(path, arm, seed, k)
            require(rec.get("mapping") == p.key(maps[arm]), "stale head assignment")
            continue
        params = 261645 if arm == "task" else 105657

        def build(*args, **kwargs):
            model = train.MotionNetwork(*args, **kwargs)
            require(
                sum(x.numel() for x in model.parameters()) == params, "parameter count"
            )
            return model

        cfg = config(arm, seed)
        data, detail = experiments.p0(
            tasks,
            dict(lib="all", fold=k, config=cfg),
            model_factory=build,
            head_groups=maps[arm],
        )
        p.validate(spec(tasks, arm), p.cells(tasks, fold=k), data, "P0", True)
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            new = Path(staging) / path.name
            np.savez_compressed(new, **data)
            detail.update(
                job=[arm, seed, k],
                parameters=params,
                config=cfg,
                sha256=p.digest(new),
                mapping=p.key(maps[arm]),
            )
            p.atomic(path.with_suffix(".json"), detail)
            new.replace(path)
        print(path.name, flush=True)


def check_job(path, arm, seed, k):
    rec = p.read(path.with_suffix(".json"))
    require(
        rec["job"] == [arm, seed, k]
        and rec["sha256"] == p.digest(path)
        and rec["config"] == config(arm, seed)
        and rec["parameters"] == (261645 if arm == "task" else 105657),
        path.name,
    )
    return rec


def summarize(tasks, folder, supplement):
    maps, _ = routing(tasks)
    specs = {a: spec(tasks, a) for a in ARMS}
    pool = defaultdict(list)

    def collect(arm, seed, fold, path):
        expected = p.cells(tasks, fold=fold)
        with np.load(path, allow_pickle=False) as z:
            p.validate(specs[arm], expected, z, "P0", fold is not None)
            for t, k in expected:
                scores = z[p.prefix(t, k) + "out"].astype(float)
                for metric, value in report.metric(tasks[t], k, neural=scores).items():
                    if metric != "ba_excl_single":
                        pool[arm, seed, t, metric].append(value)

    for item in references(tasks, supplement):
        collect(*item)
    for arm, seed, k in jobs():
        path = folder / f"{arm}-{seed}-{k}.npz"
        rec = check_job(path, arm, seed, k)
        require(rec.get("mapping") == p.key(maps[arm]), path.name + " mapping")
        collect(arm, seed, k, path)
    rows = []
    for (arm, seed, t, metric), values in sorted(pool.items()):
        value = report.average(values)
        require(
            len(values) == len(tasks[t].test) and value is not None,
            t + " incomplete folds",
        )
        rows.append(dict(arm=arm, seed=seed, task=t, metric=metric, value=value))
    require(len(rows) == 2070, "task metric coverage")
    report.csvfile(folder, "tasks.csv", rows)
    p.atomic(folder / "routing.json", maps)
    print("Saved", folder / "tasks.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "run", "report"])
    args = parser.parse_args()
    tasks = p.load_tasks()
    p.verify_dataset(tasks)
    folder = p.OUTPUT / "heads"
    source = p.OUTPUT / "supplement"
    routing(tasks)
    if args.action in ("run", "check"):
        for arm, seed, k, path in references(tasks, source):
            with np.load(path, allow_pickle=False) as z:
                p.validate(
                    spec(tasks, arm), p.cells(tasks, fold=k), z, "P0", k is not None
                )
        print("Verified reference predictions;", len(jobs()), "additional jobs")
    if args.action == "run":
        run(tasks, folder)
    if args.action != "check":
        summarize(tasks, folder, source)


if __name__ == "__main__":
    main()
