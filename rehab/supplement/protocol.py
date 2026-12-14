import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CORE = HERE.parent
CODE = PROJECT / "configs"
DATA = Path(os.getenv("REHAB_DATA", PROJECT / "data" / "rehabpile")).resolve()
OUTPUT = Path(os.getenv("REHAB_OUTPUT", PROJECT / "outputs")).resolve()
REF = OUTPUT / "main"
FP = "6079dedb1f9976b24ddf17543177918b"
FF = "487ae294a8ea8331efee8f39bb062304"
HOLD = ("IRDS", "KIMORE", "UIPRMD")
LIBS = ("EHE", "IRDS", "KERAAL", "KIMORE", "KINECAL", "SPHERE", "UCDHE", "UIPRMD")
ROUNDS = (0, 1, 2)
MODES = ("raw", "aligned")
MEMBERS = range(1, 7)
FROZEN = [f"E1-m{i}" for i in MEMBERS] + ["E2-et"] + ["E6-lodo-" + x for x in HOLD]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(p, algorithm="sha256"):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def md(data):
    return hashlib.md5(data).hexdigest()


def key(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def atomic(p, obj):
    tmp = p.with_suffix(".tmp." + str(os.getpid()))
    with tmp.open("w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def archived(job):
    tree = job == "E2-et"
    return (
        REF / job / ("et_preds.npz" if tree else "preds.npz"),
        REF / job / ("et_preds.meta.json" if tree else "run.meta.json"),
    )


def inputs():
    yield (CODE / "dataset.json")
    yield (CORE / "axes.py")
    for n in ["train", "lodo", "et", "metrics"]:
        yield (CORE / (n + ".py"))
    for j in FROZEN:
        yield from archived(j)
        if j.startswith("E6-"):
            yield (REF / j / "per_task_final.json")
    yield (REF / "S2/per_task_final.json")


def group(t):
    return t.rsplit("_", 1)[0]


def load_tasks():
    tasks = {}
    for p in sorted(DATA.glob("*.npz")):
        t = p.stem
        with np.load(p, allow_pickle=False) as z:
            test = z["test"]
            y = z["y"].ravel()
            ids = np.char.strip(z["subj"].astype(str))
        require(
            test.dtype == bool
            and test.ndim == 2
            and (test.shape[1] == len(y) == len(ids))
            and np.isfinite(y).all()
            and (test.sum(0).max() <= 1)
            and (test.sum(1).min() >= 2),
            t,
        )
        valid = all(v.lower() not in ("", "nan", "none") for v in ids)
        require(valid == (t != "SPHERE_clf_bn_WUS"), "unexpected ID quality " + t)
        if not valid:
            ids = np.full(len(y), "x", dtype="<U16")
            for k, b in enumerate(test):
                ids[b] = "fold%d" % k
        c = int(y.max()) + 1 if "_clf_" in t else 1
        if c > 1:
            require(np.array_equal(np.unique(y), np.arange(c)), t + " classes")
        tasks[t] = SimpleNamespace(
            y=y,
            test=test,
            ids=ids,
            c=c,
            lib=t.split("_")[0],
            limits=read(p.with_suffix(".json")).get("score_range"),
        )
    require(
        len(tasks) == 60 and sorted({a.lib for a in tasks.values()}) == list(LIBS),
        "task universe",
    )
    require(sum(len(a.test) for a in tasks.values()) == 341, "fold count")
    for t, a in tasks.items():
        a.width = max((b.c for n, b in tasks.items() if group(n) == group(t)))
        a.train = []
        a.own = []
        for k, b in enumerate(a.test):
            excluded = set().union(
                *(
                    set(q.ids[q.test[k]])
                    for q in tasks.values()
                    if a.lib == q.lib and k < len(q.test)
                )
            )
            tr = np.flatnonzero(~np.isin(a.ids, list(excluded)))
            own = np.flatnonzero(~np.isin(a.ids, a.ids[b]))
            require(len(tr) >= 10 and np.isin(tr, own).all(), t + " invalid split")
            a.train.append(tr)
            a.own.append(own)
    require(
        sum((len(x) != len(y) for a in tasks.values() for x, y in zip(a.train, a.own)))
        == 217,
        "train delta",
    )
    return tasks


def cells(tasks, lib="all", fold=None):
    return [
        (t, k)
        for t, a in tasks.items()
        if lib in ("all", a.lib)
        for k in range(len(a.test))
        if fold in (None, k)
    ]


def prefix(t, k):
    return f"{t}__f{k}__"


def content_digest(directory):
    h = hashlib.sha256()
    for f in sorted(directory.glob("*.npz")):
        h.update(f.name.encode())
        h.update(json.dumps(read(f.with_suffix(".json")), sort_keys=True).encode())
        with np.load(f, allow_pickle=False) as z:
            for k in sorted(z.files):
                a = z[k]
                h.update(str((k, a.shape, a.dtype.str)).encode())
                h.update(a.tobytes())
    return h.hexdigest()


def verify_dataset(tasks):
    manifest = read(CODE / "dataset.json")
    files = sorted(p for p in DATA.iterdir() if p.suffix in (".npz", ".json"))
    require(
        [p.name for p in files]
        == sorted(v.split("  ", 1)[1] for v in manifest["files"]),
        "input inventory",
    )
    lines = [digest(p, "md5") + "  " + p.name for p in files]
    data_fp = md("\n".join(lines).encode())
    if data_fp != FP:
        require(
            content_digest(DATA) == manifest["content_sha256"],
            "array or metadata mismatch",
        )
    else:
        require(
            sorted(lines) == sorted(manifest["files"])
            and data_fp == manifest["data_total"],
            "input fingerprint",
        )
    masks = [t + ":" + md(a.test.tobytes()) for t, a in tasks.items()]
    require(
        md("\n".join(masks).encode()) == FF == manifest["folds_total"], "fold mismatch"
    )
    return data_fp


def verify_inputs(tasks):
    data_fp = verify_dataset(tasks)
    for j in FROZEN:
        p, m = archived(j)
        meta = read(m)
        require(
            meta["job_id"] == j
            and meta["times"]["rc"] == 0
            and (meta["data"]["data_fingerprint"] == data_fp),
            j + " metadata",
        )
        require(
            any(
                Path(v["path"]).name == p.name and digest(p, "md5") == v["md5"]
                for v in meta["outputs"]
            ),
            j + " frozen output hash",
        )
        if j != "E2-et":
            require(meta["folds"]["fold_fingerprint"] == FF, j + " folds")
        if j.startswith("E1-") or j == "E2-et":
            script = "et.py" if j == "E2-et" else "train.py"
            require(
                digest(CORE / script, "md5") == meta["code"]["md5"], script + " version"
            )
        if j.startswith("E1-"):
            a = meta["config"]["effective_config"]
            require(
                a["tr_names"] == list(tasks)
                and a["head"] == a["film"] == "group"
                and (not a["no_det"])
                and (not a["no_aug"])
                and (not a["perturb"])
                and (a["train_frac"] == 1)
                and (a["seed"] in (0, 1)),
                j + " training settings",
            )
        if j == "E2-et":
            a = meta["config"]["effective_config"]
            require(
                a["split"] == "task" and a["trees"] == 500 and (a["folds"] == 8),
                j + " settings",
            )
    files = list(inputs()) + [CODE / "jobs.json", *sorted(CORE.rglob("*.py"))]

    def label(f):
        if f.is_relative_to(REF):
            return "main/" + f.relative_to(REF).as_posix()
        return f.relative_to(PROJECT).as_posix()

    return dict(data=data_fp, folds=FF, sha256={label(p): digest(p) for p in files})


def config(m, r):
    a = read(archived("E1-m%d" % m)[1])["config"]["effective_config"]
    fields = "enc inp width epochs seed head film znorm axes batch lr drop train_frac perturb no_aug".split()
    cfg = {k: a[k] for k in fields}
    cfg["seed"] += 2 * r
    return cfg


def plan(tasks):
    jobs = []
    for r in ROUNDS:
        for m in MEMBERS:
            cfg = config(m, r)
            for lib in (*LIBS, "all") if r else LIBS:
                for k in sorted({k for t, k in cells(tasks, lib)}):
                    jobs.append(
                        dict(
                            id=f"P0-r{r}-{lib}-m{m}-f{k}",
                            stage="P0",
                            lib=lib,
                            fold=k,
                            member=m,
                            rep=r,
                            config=cfg,
                        )
                    )
    for split in ("task", "lib"):
        for lib in LIBS:
            jobs.append(
                dict(
                    id="P1-" + split + "-" + lib,
                    stage="P1",
                    lib=lib,
                    split=split,
                    trees=500,
                )
            )
    for lib in HOLD:
        for r in ROUNDS:
            for mode in MODES:
                jobs.append(
                    dict(
                        id=f"P2-{lib}-r{r}-{mode}",
                        stage="P2",
                        lib=lib,
                        rep=r,
                        mode=mode,
                        seed=r,
                        epochs=60,
                        width=64,
                        lr=0.002,
                        batch=32,
                        drop=0.2,
                    )
                )
    return jobs


def job_cells(tasks, j):
    return cells(tasks, j.get("lib", "all"), j.get("fold"))


def validate(tasks, expected, z, kind, strict=False, split="lib"):
    keys = set()
    for t, k in expected:
        a = tasks[t]
        b = prefix(t, k)
        idx = z[b + "idx"]
        v = z[b + "out"]
        keys.update((b + "idx", b + "out"))
        require(
            idx.dtype.kind in "iu" and np.array_equal(idx, np.flatnonzero(a.test[k])),
            b + " test indices",
        )
        width = a.width if kind == "P0" else a.c
        shape = (len(idx),) if kind == "P2" else (len(idx), width)
        require(
            v.shape == shape and v.dtype.kind == "f" and np.isfinite(v).all(),
            b + " outputs",
        )
        if kind == "P1" and a.c > 1:
            require(
                v.min() >= 0
                and v.max() <= 1
                and np.allclose(v.sum(1), 1, rtol=0, atol=1e-05),
                b + " probability",
            )
        if kind == "P0" and a.c == 1:
            y = a.y[a.train[k]].astype(float)
            for name, f in [("mu", np.mean), ("sigma", np.std)]:
                keys.add(b + name)
                require(abs(float(z[b + name].item()) - f(y)) < 1e-07, b + name)
            keys.add(b + "target_scale")
            require(z[b + "target_scale"].item() == "original", b + " scale")
            if a.limits:
                lo, hi = a.limits
                require(
                    v.min() >= lo - 1e-05 and v.max() <= hi + 1e-05, b + " score range"
                )
        if strict and kind in ("P0", "P1"):
            keys.add(b + "train")
            tr = a.own[k] if split == "task" else a.train[k]
            require(np.array_equal(z[b + "train"], tr), b + " training indices")
    actual = set(z.files if hasattr(z, "files") else z)
    require(
        {k for k in actual if k.endswith(("__idx", "__out"))}
        == {k for k in keys if k.endswith(("__idx", "__out"))},
        "missing or extra cells",
    )
    if strict:
        require(actual == keys, "unexpected array keys")
