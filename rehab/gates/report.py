import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..supplement import protocol as p
from ..supplement import report as r
from ..supplement.protocol import atomic, cells, digest, key, read, require
from . import run as a
from .run import ARMS, OUT


def summarize():
    t, m = a.setup()
    RUN = key(m)
    require(RUN == key(read(OUT / "manifest.json")), "changed inputs")
    dest = OUT / "report"
    if dest.exists():
        check = read(dest / "audit.json")
        require(
            check["run"] == RUN
            and all((digest(OUT / v) == h for v, h in check["sha256"].items())),
            "previous audit",
        )
        return
    tmp = Path(tempfile.mkdtemp(dir=OUT, prefix=".report-"))
    files = ["manifest.json"]
    data = {"A_archive": r.fetch(p.archived("E1-m1")[0], cells(t), t, "P0")}
    rows = []
    exposures = {}
    times = []
    for arm in ARMS:
        bank = {}
        meanbank = {}
        for k in range(8):
            d = OUT / "jobs" / (arm + "-f" + str(k))
            rec = a.verify(t, m, arm, k, d)
            h = key(rec["info"]["exposure"])
            require(exposures.setdefault(k, h) == h, "training mismatch")
            require(
                rec["info"]["total"] == (110265 if arm == "B_fixed" else 113145),
                "capacity",
            )
            times.append(
                dict(
                    arm=arm,
                    fold=k,
                    seconds=rec["elapsed"],
                    parameters=rec["info"]["total"],
                )
            )
            files.extend(
                str((d / f).relative_to(OUT)) for f in [*rec["files"], "complete.json"]
            )
            r.update(bank, r.fetch(d / "predictions.npz", cells(t, fold=k)))
            if arm in ("B_fixed", "D_shared"):
                continue
            if arm == "C_gate":
                with np.load(d / "gates.npz", allow_pickle=False) as z:
                    require(
                        set(z.files) == {n for n, _ in cells(t, fold=k)}, "gate tasks"
                    )
                    for n in z.files:
                        w = z[n]
                        require(
                            w.shape == (len(bank[n, k]), 48)
                            and np.isfinite(w).all()
                            and (w.min() >= 0)
                            and (w.max() <= 1),
                            "gate",
                        )
                        rows.append(
                            dict(
                                arm=arm,
                                task=n,
                                fold=k,
                                group=p.group(n),
                                joint="all",
                                mean=w.mean(),
                                std=w.std(),
                                within_sample_joint_std=0,
                            )
                        )
                continue
            with (
                np.load(d / "gates.npz", allow_pickle=False) as z,
                np.load(d / "mean_gate.npz", allow_pickle=False) as aux,
            ):
                require(
                    set(z.files) == set(aux.files) == {n for n, _ in cells(t, fold=k)},
                    "gate tasks",
                )
                for n in z.files:
                    w = z[n]
                    nj = 1 if arm == "J0" else read(p.DATA / (n + ".json"))["n_joints"]
                    require(
                        w.shape == (len(bank[n, k]), nj, 48)
                        and np.isfinite(w).all()
                        and (w.min() >= 0)
                        and (w.max() <= 1),
                        "gate",
                    )
                    pred = aux[n]
                    require(
                        pred.shape == bank[n, k].shape and np.isfinite(pred).all(),
                        "replacement predictions",
                    )
                    if arm == "J0":
                        require(
                            np.allclose(pred, bank[n, k], atol=1e-05, rtol=1e-06),
                            "broadcast invariant",
                        )
                    meanbank[n, k] = pred.astype(float)
                    for j in range(nj):
                        rows.append(
                            dict(
                                arm=arm,
                                task=n,
                                fold=k,
                                group=p.group(n),
                                joint=j if arm == "J1" else "all",
                                mean=w[:, j].mean(),
                                std=w[:, j].std(),
                                within_sample_joint_std=w.std(axis=1).mean(),
                            )
                        )
        require(set(bank) == set(cells(t)), "incomplete predictions")
        data[arm] = bank
        if arm == "J1":
            data["J1_mean"] = meanbank
    r.csvfile(tmp, "gates.csv", rows)
    r.csvfile(tmp, "timing.csv", times)
    folds = []
    stats = defaultdict(dict)
    for arm, bank in data.items():
        acc = defaultdict(list)
        for n, k in cells(t):
            for f, x in r.metric(t[n], k, neural=bank[n, k]).items():
                x = r.average([x])
                folds.append(dict(arm=arm, task=n, fold=k, metric=f, value=x))
                acc[n, f].append(x)
        for (n, f), xs in acc.items():
            valid = tuple((i for i, v in enumerate(xs) if v is not None))
            require(
                valid and (arm == "A_archive" or valid == stats[n, f]["valid"]),
                "support",
            )
            stats[n, f].update(valid=valid, **{arm: r.average(xs)})
    r.csvfile(tmp, "folds.csv", folds)
    tasks = []
    groups = defaultdict(list)
    for (n, f), v in stats.items():
        row = {arm: v[arm] for arm in data}
        row.update({f"J1_minus_{b}": v["J1"] - v[b] for b in data if b != "J1"})
        row.update(
            {
                "C_minus_" + b[0]: v["C_gate"] - v[b]
                for b in ["B_fixed", "D_shared", "A_archive"]
            }
        )
        tasks.append(dict(task=n, metric=f, valid_folds=len(v["valid"]), **row))
        groups[t[n].lib, f].append(row)
        if f != "mae":
            groups["39_tasks", f].append(row)
            if t[n].lib != "KINECAL":
                groups["35_without_KINECAL", f].append(row)
            if t[n].lib != "SPHERE":
                groups["38_without_SPHERE", f].append(row)
    means = []
    for (s, f), vs in sorted(groups.items()):
        if s[0].isdigit():
            require(len(vs) == int(s[:2]), "task count")
        means.append(
            dict(
                scope=s,
                metric=f,
                tasks=len(vs),
                **{k: r.average(v[k] for v in vs) for k in vs[0]},
            )
        )
    r.csvfile(tmp, "tasks.csv", tasks)
    r.csvfile(tmp, "means.csv", means)
    hashes = {x: digest(OUT / x) for x in files}
    hashes.update({"report/" + f.name: digest(f) for f in tmp.iterdir()})
    atomic(
        tmp / "audit.json",
        dict(
            run=RUN,
            jobs=len(ARMS) * 8,
            cells_per_arm=341,
            seed=0,
            status="verified",
            sha256=hashes,
        ),
    )
    os.rename(tmp, dest)


if __name__ == "__main__":
    summarize()
