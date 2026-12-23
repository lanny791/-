import hashlib
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .protocol import DATA, job_cells, key, prefix, require


@lru_cache(maxsize=1)
def neural_data(names):
    from .. import train

    return {n: train.TaskInfo(str(DATA), n) for n in names}


def p0(tasks, j, model_factory=None, head_groups=None):
    from .. import train

    names = tuple((t for t, a in tasks.items() if j["lib"] in ("all", a.lib)))
    a = SimpleNamespace(**j["config"], tr_names=list(names), verbose=True)
    train.set_deterministic(a.seed)
    info = neural_data(names)
    k = j["fold"]
    tr, te = train.split_fold(info, k, a.train_frac, a.seed)
    exposure = {}
    for n in names:
        t = tasks[n]
        excluded = set()
        for q in tasks.values():
            if q.lib == t.lib and k < len(q.test):
                excluded.update(q.ids[q.test[k]])
        ref = np.flatnonzero(~np.isin(t.ids, list(excluded)))
        require(np.array_equal(tr[n], ref) and len(ref) >= 4, n + " training subset")
        exposure[n] = dict(
            n=len(ref),
            batch_updates=a.epochs
            * (len(ref) // a.batch + int(len(ref) % a.batch > 1)),
            rows=key(ref.tolist()),
        )
    _, preds = train.run_fold(
        info, a, k, a.seed, None, model_factory=model_factory, head_groups=head_groups
    )
    require(set(preds) == {t for t, _ in job_cells(tasks, j)}, "P0 incomplete")
    out = {}
    for n, d in preds.items():
        b = prefix(n, k)
        out[b + "train"] = tr[n].astype(np.int32)
        for field, v in d.items():
            if field == "target_scale" and tasks[n].c > 1:
                continue
            out[b + field] = np.asarray(v)
    return (out, dict(exposure=exposure))


def p1(tasks, j, threads):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    from ..et import et_features

    out = {}
    for n, a in tasks.items():
        if a.lib != j["lib"]:
            continue
        with np.load(DATA / (n + ".npz"), allow_pickle=False) as z:
            f = et_features(z["X"].astype(np.float32))
        for k, mask in enumerate(a.test):
            te = np.flatnonzero(mask)
            tr = a.own[k] if j["split"] == "task" else a.train[k]
            options = dict(n_estimators=j["trees"], random_state=k, n_jobs=threads)
            if a.c > 1:
                model = ExtraTreesClassifier(
                    max_features="sqrt", class_weight="balanced", **options
                )
                model.fit(f[tr], a.y[tr].astype(int))
                v = np.zeros((len(te), a.c), np.float32)
                v[:, model.classes_.astype(int)] = model.predict_proba(f[te])
            else:
                model = ExtraTreesRegressor(max_features=0.3, **options)
                model.fit(f[tr], a.y[tr].astype(float))
                v = model.predict(f[te]).reshape(-1, 1).astype(np.float32)
            b = prefix(n, k)
            out.update(
                {
                    b + "train": tr.astype(np.int32),
                    b + "idx": te.astype(np.int32),
                    b + "out": v,
                }
            )
            print("tree", n, k, "complete", flush=True)
    return (out, dict(threads=threads, seed="fold index"))


def signatures(n):
    with np.load(DATA / (n + ".npz"), allow_pickle=False) as z:
        return [
            hashlib.sha256(str(x.shape).encode() + x.tobytes()).digest() for x in z["X"]
        ]


def match(n, peer, tasks):
    a, b = (signatures(n), signatures(peer))
    if a == b:
        return tasks[peer].y
    lookup = {}
    for h, y in zip(b, tasks[peer].y):
        if h in lookup and lookup[h] != y:
            return None
        lookup[h] = y
    if len(a) != len(b) or sorted(a) != sorted(b):
        return None
    return np.asarray([lookup[h] for h in a])


def derive_rules(hold, task_items):
    tasks = dict(task_items)
    require(all(a.lib != hold for a in tasks.values()), "target in source rules")
    rules = {}
    for n, a in tasks.items():
        if "_clf_bn_" not in n:
            continue
        if a.lib in ("KIMORE", "UIPRMD"):
            peer = n.replace("_clf_bn_", "_reg_")
            y = match(n, peer, tasks)
            require(y is not None, "unmatched paired source " + n)
            gap = float(
                y[a.y == 1].astype(float).mean() - y[a.y == 0].astype(float).mean()
            )
            require(
                np.isfinite(gap) and abs(gap) > 1e-09, n + " no identifiable direction"
            )
            rules[n] = dict(sign=1 if gap > 0 else -1, anchor=peer, source_gap=gap)
            rules[peer] = dict(sign=1, anchor="native continuous score")
        elif a.lib in ("KERAAL", "UCDHE"):
            peer = n.replace("_clf_bn_", "_clf_mc_")
            y = match(n, peer, tasks)
            if y is None:
                continue
            sets = [set(y[a.y == v]) for v in (0, 1)]
            if (
                sets[0] & sets[1]
                or min(map(len, sets)) != 1
                or max(map(len, sets)) <= 1
            ):
                continue
            rules[n] = dict(
                sign=1 if len(sets[1]) == 1 else -1,
                anchor=peer,
                classes=[sorted(map(int, s)) for s in sets],
            )
    require(
        rules and all(tasks[t].lib != hold for t in rules),
        "empty/contaminated P2 source",
    )
    return dict(sorted(rules.items()))


def source_rules(tasks, hold):
    sources = {n: a for n, a in tasks.items() if a.lib != hold}
    cache = vars(source_rules).setdefault("by_hold", {})
    if hold not in cache:
        cache[hold] = derive_rules(hold, sources.items())
    return cache[hold]


def p2(tasks, j):
    import torch
    import torch.nn.functional as F

    from .. import train

    hold = j["lib"]
    rules = source_rules(tasks, hold)
    names = tuple(rules)
    info = neural_data(names)
    seed = j["seed"]
    train.set_deterministic(seed)
    dev = train.DEV
    X, Y, A = ({}, {}, {})
    signs = {}
    for n, ti in info.items():
        require(ti.lib != hold, "target leakage")
        X[n] = train.build_inputs(ti, train.Geo(ti, ti.raw), "pt")
        A[n] = train.adjacency(ti.J, ti.edges).to(dev)
        signs[n] = rules[n]["sign"] if j["mode"] == "aligned" else 1
        Y[n] = torch.from_numpy(train.pct_rank(ti.y.astype(float) * signs[n])).to(dev)
    model = train.MotionNetwork(
        [1],
        cin=10,
        w=j["width"],
        dz=j["width"],
        drop=j["drop"],
        enc="gcn",
        n_dom=0,
        n_axis=0,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=j["lr"], weight_decay=0.01)
    bs = j["batch"]
    steps = sum((ti.N + bs - 1) // bs for ti in info.values())
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=j["lr"], total_steps=steps * j["epochs"], pct_start=0.1
    )
    rng = np.random.default_rng(seed)
    for ep in range(j["epochs"]):
        model.train()
        for i in rng.permutation(len(names)):
            n = names[i]
            perm = rng.permutation(info[n].N)
            for s in range(0, len(perm), bs):
                b = perm[s : s + bs]
                if len(b) < 2:
                    continue
                x = train.augment(X[n][b])
                v = model(x, 0, A[n], 0, None).squeeze(1)
                loss = F.huber_loss(v, Y[n][b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                schedule.step()
        print("      ep %d/%d" % (ep + 1, j["epochs"]), flush=True)
    model.eval()
    out = {}
    with torch.no_grad():
        for n, a in tasks.items():
            if a.lib != hold:
                continue
            ti = train.TaskInfo(str(DATA), n)
            x = train.build_inputs(ti, train.Geo(ti, ti.raw), "pt")
            adj = train.adjacency(ti.J, ti.edges).to(dev)
            for k, mask in enumerate(ti.test):
                ix = np.flatnonzero(mask)
                b = prefix(n, k)
                out[b + "idx"] = ix.astype(np.int32)
                out[b + "out"] = (
                    model(x[ix], 0, adj, 0, None)
                    .squeeze(1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
    return (
        out,
        dict(rules=rules, applied=signs, normalization="unlabelled target set"),
    )
