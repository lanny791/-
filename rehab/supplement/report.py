import csv
import math
import os
import tempfile
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np

from ..metrics import auc_bin, auc_multi, bal_acc, rank1, softmax
from .protocol import (
    HOLD,
    MEMBERS,
    MODES,
    REF,
    ROUNDS,
    archived,
    atomic,
    cells,
    digest,
    job_cells,
    key,
    prefix,
    read,
    require,
    validate,
)


def metric(a, k, neural=None, tree=None, transfer=None):
    y = a.y[a.test[k]].astype(np.int64 if a.c > 1 else np.float64)
    if transfer is not None:
        s = transfer.ravel().astype(float)
        if a.c == 2:
            return {"auc": auc_bin(y, s)}
        require(a.c == 1, "non-ordinal transfer endpoint")
        if len(y) < 3 or np.allclose(y, y[0]) or np.allclose(s, s[0]):
            return {"rho": np.nan}
        return {"rho": np.corrcoef(rank1(y), rank1(s))[0, 1]}
    if a.c == 1:
        score = (
            tree if neural is None else neural if tree is None else (neural + tree) / 2
        )
        if a.limits:
            score = np.clip(score, *a.limits)
        return {"mae": np.abs(score.ravel() - y).mean()}
    p = softmax(neural)[:, : a.c] if neural is not None else tree
    if tree is not None and neural is not None:
        p = (p + tree) / 2
    chosen = p.argmax(1)
    return dict(
        acc=np.mean(chosen == y),
        ba=bal_acc(y, chosen),
        auc=auc_bin(y, p[:, 1]) if a.c == 2 else auc_multi(y, p),
        ba_excl_single=bal_acc(y, chosen) if len(np.unique(y)) > 1 else np.nan,
    )


def average(vals):
    good = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return math.fsum(good) / len(good) if good else None


def confirm(actual, expected, label):
    v = average([actual])
    w = average([expected])
    require(
        v is None
        and w is None
        or (v is not None and w is not None and (abs(v - w) < 1e-07)),
        f"{label} {v} != {w}",
    )


def fetch(p, expected, tasks=None, kind=None):
    with np.load(p, allow_pickle=False) as z:
        if tasks is not None:
            validate(tasks, expected, z, kind)
        return {(t, k): z[prefix(t, k) + "out"].astype(float) for t, k in expected}


def update(pool, values):
    require(pool.keys().isdisjoint(values), "duplicate predictions")
    pool.update(values)


def ensemble(arrays, expected):
    require(
        len(arrays) == 6 and all(set(a) == set(expected) for a in arrays),
        "incomplete ensemble",
    )
    return {c: np.mean([v[c] for v in arrays], axis=0) for c in expected}


@lru_cache(maxsize=1)
def frozen(root):
    return read(root / "S2/per_task_final.json")["tasks"]


def baseline(tasks):
    expected = cells(tasks)
    members = [fetch(archived(f"E1-m{m}")[0], expected, tasks, "P0") for m in MEMBERS]
    neural = ensemble(members, expected)
    tree = fetch(archived("E2-et")[0], expected, tasks, "P1")
    original = frozen(REF)
    require(set(original) == set(tasks), "S2 tasks")
    valid = 0
    for n, a in tasks.items():
        scores = defaultdict(list)
        for k in range(len(a.test)):
            c = (n, k)
            row = metric(a, k, neural[c], tree[c])
            ref = original[n]["folds"][k]
            require(
                ref["fold"] == k and ref["n"] == int(a.test[k].sum()),
                "S2 test coverage",
            )
            for field, value in row.items():
                if field == "ba_excl_single":
                    continue
                confirm(value, ref[field], f"{c} S2 {field}")
                scores[field].append(value)
                if field == "auc" and np.isfinite(value):
                    valid += 1
        for field, v in scores.items():
            confirm(average(v), original[n][field], n + " S2 " + field)
    require(valid == 199, "S2 valid AUC folds")
    transfer = {}
    for h in HOLD:
        j = "E6-lodo-" + h
        ref = read(REF / j / "per_task_final.json")["tasks"]
        data = fetch(archived(j)[0], cells(tasks, h), tasks, "P2")
        grouped = defaultdict(list)
        for (n, k), v in data.items():
            for field, x in metric(tasks[n], k, transfer=v).items():
                grouped[n, field].append(x)
        for (n, field), xs in grouped.items():
            confirm(average(xs), ref[n][field], n + " E6 " + field)
        update(transfer, data)
    return (neural, tree, transfer)


def csvfile(out, name, rows):
    require(rows, name + " empty")
    with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def publish(tasks, out, state, rh, receipts):
    orig, oldtree, e6 = baseline(tasks)
    dest = out / "reports"
    tmp = type(out)(tempfile.mkdtemp(dir=dest, prefix=".pending-"))
    expected = cells(tasks)
    tg = [c for c in expected if tasks[c[0]].lib in HOLD]
    banks = defaultdict(dict)
    exposure = {}
    for j in state["jobs"]:
        jid = j["id"]
        p = out / "jobs" / jid / "predictions.npz"
        require(digest(p) == receipts[jid]["sha256"], jid + " receipt changed")
        block = fetch(p, job_cells(tasks, j))
        if j["stage"] == "P0":
            side = "shared" if j["lib"] == "all" else "local"
            bank = (side, j["rep"], j["member"])
            for n, v in receipts[jid]["detail"]["exposure"].items():
                exposure[side, j["rep"], j["member"], n, j["fold"]] = v
        elif j["stage"] == "P1":
            bank = ("ET", j["split"])
        else:
            bank = ("transfer", j["rep"], j["mode"])
        update(banks[bank], block)
    for (side, r, m, n, k), v in exposure.items():
        if side == "local" and r > 0:
            require(
                v == exposure["shared", r, m, n, k], "unequal local training exposure"
            )
    tree = {s: banks["ET", s] for s in ("task", "lib")}
    checks = []
    for t, k in expected:
        a = tasks[t]
        same = np.array_equal(a.train[k], a.own[k])
        change = float(np.max(np.abs(tree["lib"][t, k] - tree["task"][t, k])))
        if same:
            require(change < 1e-06, "P1 unchanged split changed prediction " + t)
        checks.append(
            dict(
                task=t,
                fold=k,
                train_lib=len(a.train[k]),
                train_task=len(a.own[k]),
                same_set=same,
                max_abs_split_change=change,
                max_abs_archive_change=float(
                    np.max(np.abs(oldtree[t, k] - tree["task"][t, k]))
                ),
            )
        )
    require(sum(not row["same_set"] for row in checks) == 217, "P1 count")
    csvfile(tmp, "tree_checks.csv", checks)
    foldrows = []
    values = {}

    def emit(label, r, fn, subset=expected):
        acc = defaultdict(list)
        for t, k in subset:
            a = tasks[t]
            result = fn(a, k, (t, k))
            for field, z in result.items():
                if np.isfinite(z):
                    require(
                        -1 <= z <= 1
                        if field == "rho"
                        else z >= 0
                        if field == "mae"
                        else 0 <= z <= 1,
                        "invalid metric " + field,
                    )
                else:
                    require(
                        np.isnan(z) and field in ("auc", "rho", "ba_excl_single"),
                        "invalid metric",
                    )
                x = float(z) if np.isfinite(z) else None
                foldrows.append(
                    dict(
                        arm=label,
                        rep=r,
                        dataset=a.lib,
                        task=t,
                        fold=k,
                        n=int(a.test[k].sum()),
                        metric=field,
                        value=x,
                    )
                )
                acc[t, field].append(x)
        values[label, r] = {
            k: (average(v), sum(z is not None for z in v), len(v))
            for k, v in acc.items()
        }

    emit("archive_S2", "archive", lambda a, k, c: metric(a, k, orig[c], oldtree[c]))
    emit("archive_E6", "archive", lambda a, k, c: metric(a, k, transfer=e6[c]), tg)
    for split in tree:
        emit(
            "tree_" + split, "fixed", lambda a, k, c: metric(a, k, tree=tree[split][c])
        )
    for r in ROUNDS:
        for side in ("shared", "local"):
            net = (
                orig
                if side == "shared" and r == 0
                else ensemble([banks[side, r, m] for m in MEMBERS], expected)
            )
            emit(side, r, lambda a, k, c: metric(a, k, net[c]))
            for split in tree:
                emit(
                    side + "_" + split,
                    r,
                    lambda a, k, c: metric(a, k, net[c], tree[split][c]),
                )
        for mode in MODES:
            tr = banks["transfer", r, mode]
            require(set(tr) == set(tg), "P2 coverage")
            for t, k in tg:
                if "_clf_bn_" in t and tasks[t].lib in ("KIMORE", "UIPRMD"):
                    q = t.replace("_clf_bn_", "_reg_")
                    require(
                        np.array_equal(tasks[q].test[k], tasks[t].test[k])
                        and np.allclose(tr[t, k], tr[q, k], rtol=0, atol=1e-06),
                        "P2 paired predictions",
                    )
            emit(
                "transfer_" + mode, r, lambda a, k, c: metric(a, k, transfer=tr[c]), tg
            )
    csvfile(tmp, "fold_metrics.csv", foldrows)
    rows = []
    for (arm, r), table in values.items():
        for (t, f), (x, valid, total) in table.items():
            rows.append(
                dict(
                    arm=arm,
                    rep=r,
                    dataset=tasks[t].lib,
                    task=t,
                    metric=f,
                    value=x,
                    valid_folds=valid,
                    all_folds=total,
                )
            )
    csvfile(tmp, "task_metrics.csv", rows)

    def scopes(t, f, transfer):
        yield tasks[t].lib
        if f != "mae" and (not transfer):
            yield "39_tasks"
            if tasks[t].lib != "SPHERE":
                yield "38_without_SPHERE"
            if tasks[t].lib != "KINECAL":
                yield "35_without_KINECAL"

    totals = []
    for (arm, r), table in values.items():
        groups = defaultdict(list)
        for (t, f), (x, _, _) in table.items():
            for scope in scopes(
                t, f, arm.startswith("transfer") or arm == "archive_E6"
            ):
                groups[scope, f].append(x)
        for (scope, f), xs in groups.items():
            totals.append(
                dict(
                    arm=arm,
                    rep=r,
                    scope=scope,
                    metric=f,
                    value=average(xs),
                    valid_tasks=sum(x is not None for x in xs),
                    tasks=len(xs),
                )
            )
    csvfile(tmp, "means.csv", totals)
    contrasts = [
        ("P0_neural", "shared", "local"),
        ("P0_matched_fusion", "shared_lib", "local_lib"),
        ("P0_task_fusion", "shared_task", "local_task"),
        ("P1_split", "shared_lib", "shared_task"),
        ("P1_fusion_fixed_samples", "shared_lib", "shared"),
        ("P1_fusion_task_samples", "shared_task", "shared"),
        ("P1_tree_only", "tree_lib", "tree_task"),
        ("P2_direction", "transfer_aligned", "transfer_raw"),
    ]
    taskdelta = []
    contrasts_by_seed = []
    for name, left, right in contrasts:
        for r in ["fixed"] if name == "P1_tree_only" else ROUNDS:
            left_scores, b = (values[left, r], values[right, r])
            require(left_scores.keys() == b.keys(), name + " unmatched tasks")
            by = defaultdict(list)
            for (t, f), (v, nvalid, _) in left_scores.items():
                w, mvalid, _ = b[t, f]
                ok = v is not None and w is not None and (nvalid == mvalid)
                if f == "rho" and nvalid != len(tasks[t].test):
                    ok = False
                delta = v - w if ok else None
                taskdelta.append(
                    dict(
                        contrast=name,
                        rep=r,
                        task=t,
                        metric=f,
                        left=v,
                        right=w,
                        delta=delta,
                        left_valid=nvalid,
                        right_valid=mvalid,
                    )
                )
                for scope in scopes(t, f, name.startswith("P2")):
                    by[scope, f].append(delta)
            for (scope, f), ds in by.items():
                good = [x for x in ds if x is not None]
                if scope == "39_tasks" and f in ("acc", "ba", "auc"):
                    require(len(good) == 39, "incomplete classification comparison")
                contrasts_by_seed.append(
                    dict(
                        contrast=name,
                        rep=r,
                        scope=scope,
                        metric=f,
                        left=left,
                        right=right,
                        delta=average(good),
                        pairs=len(good),
                        missing=len(ds) - len(good),
                        positive=sum(x > 1e-09 for x in good),
                        ties=sum(abs(x) <= 1e-09 for x in good),
                        negative=sum(x < -1e-09 for x in good),
                    )
                )
    csvfile(tmp, "paired_tasks.csv", taskdelta)
    csvfile(tmp, "paired_means.csv", contrasts_by_seed)
    by_seed = defaultdict(list)
    for row in contrasts_by_seed:
        if row["rep"] != "fixed":
            by_seed[row["contrast"], row["scope"], row["metric"]].append(row["delta"])
    seedrows = []
    for (label, scope, f), ds in by_seed.items():
        require(len(ds) == 3, "seed coverage")
        valid = [x for x in ds if x is not None]
        seedrows.append(
            dict(
                contrast=label,
                scope=scope,
                metric=f,
                rep0=ds[0],
                rep1=ds[1],
                rep2=ds[2],
                mean=average(valid) if len(valid) == 3 else None,
                sample_sd=float(np.std(valid, ddof=1)) if len(valid) == 3 else None,
                valid_repeats=len(valid),
                same_server_r1_r2=average(ds[1:]) if None not in ds[1:] else None,
            )
        )
    csvfile(tmp, "seed_summary.csv", seedrows)
    rules = state["sources"]
    csvfile(
        tmp,
        "source_rules.csv",
        [
            dict(
                target=h,
                source=t,
                include=int(t in rules[h]),
                sign=rules[h].get(t, {}).get("sign"),
                anchor=rules[h].get(t, {}).get("anchor"),
            )
            for h in HOLD
            for t, a in tasks.items()
            if a.lib != h
        ],
    )
    atomic(tmp / "receipts.json", receipts)
    audit = dict(
        run=rh,
        status="verified",
        jobs=len(receipts),
        receipt_digest=key(receipts),
        frozen_S2_cells=341,
        classification_auc_folds=199,
        P1_changed_training_sets=217,
        P2_cells=len(tg),
        P2_no_change=[
            h for h, v in rules.items() if not any(r["sign"] < 0 for r in v.values())
        ],
        limitations=[
            "SPHERE has fold proxies",
            "UCDHE MP fold2 source metadata warning",
            "shared rep0 archived",
            "P2 subset is not E6",
            "P2 raw class-1 AUC only",
        ],
        files={p.name: digest(p) for p in tmp.iterdir()},
    )
    atomic(tmp / "audit.json", audit)
    final = dest / ("audit-" + str(time.time_ns()))
    os.replace(tmp, final)
    return final
