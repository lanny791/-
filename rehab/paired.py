from pathlib import Path
import csv, math, itertools, hashlib
from functools import lru_cache
import numpy as np
from scipy.stats import binomtest
import argparse
from .benchmark import MODELS
from .supplement import protocol as p


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(out, n, r):
    with (out / (n + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)


def library(t):
    return t.split("_")[0]


@lru_cache(None)
def freq(g):
    vec = []
    w = []
    for z in itertools.combinations_with_replacement(range(g), g):
        c = np.bincount(z, minlength=g)
        vec.append(c)
        w.append(math.factorial(g) // math.prod(math.factorial(int(j)) for j in c))
    p.require(sum(w) == g**g, 'bootstrap weights')
    return np.array(vec), np.array(w)


def boot(d, n):
    a, w = freq(len(d))
    r = (a @ d) / (a @ n)
    ix = r.argsort()
    return r[ix][np.searchsorted(w[ix].cumsum(), np.array([0.025, 0.975]) * w.sum())]


def test(d, alt="two"):
    f = np.array(list(itertools.product([-1, 1], repeat=len(d)))) @ d
    if alt == "two":
        return np.mean(np.abs(f) >= abs(d.sum()) - 1e-10)
    if alt == "greater":
        return np.mean(f >= d.sum() - 1e-10)
    return np.mean(f <= d.sum() + 1e-10)


def holm(r, p, adj):
    for family in set(j["family"] for j in r):
        a = sorted(
            [j for j in r if j["family"] == family and j[p] != ""], key=lambda j: j[p]
        )
        mx = 0
        for i, j in enumerate(a):
            mx = max(mx, min(1, j[p] * (len(a) - i)))
            j[adj] = mx


def analyze(task_metrics, heads, baseline, out):
    files = [task_metrics, heads, baseline]
    v = {}
    for i, source in enumerate(files[:2]):
        for r in read(source):
            s = r["seed" if i else "rep"]
            if not s.isdigit():
                continue
            key = (r["arm"], r["metric"], r["task"])
            p.require(int(s) not in v.setdefault(key, {}), "duplicate seed")
            v[key][int(s)] = float(r["value"])

    def val(a, m, t):
        if a == "random":
            return np.mean([val(j, m, t) for j in "ABC"], axis=0)
        x = v[a, m, t]
        p.require(
            sorted(x)
            == ([0, 2, 4] if a in ("group", "task", "A", "B", "C") else [0, 1, 2]),
            "seed mismatch",
        )
        return np.array([x[j] for j in sorted(x)])

    rng = np.random.default_rng(1222)
    results = []
    bounds = []
    groups = []
    detail = []

    def compare(family, a, b, m, scope, ref=None):
        tasks = sorted(
            t
            for arm, metric, t in v
            if arm == a
            and metric == m
            and (
                scope == "39"
                or (scope == "35" and library(t) != "KINECAL")
                or library(t) == scope
                or (scope == "25" and t in ref)
            )
        )
        if scope.isdigit():
            p.require(len(tasks) == int(scope), "task coverage")
        scale = 100 if m in ("acc", "ba") else 1
        l = np.array([val(a, m, t) for t in tasks]) * scale
        r = (
            np.array([val(b, m, t) if ref is None else [ref[t]] * 3 for t in tasks])
            * scale
        )
        mat = l - r
        y = mat.mean(1)
        p.require(np.isfinite(y).all(), "non-finite difference")
        libs = np.array([library(t) for t in tasks])
        u = sorted(set(libs))
        g = len(u)
        d = np.array([y[libs == k].sum() for k in u])
        n = np.array([(libs == k).sum() for k in u])
        key = dict(
            family=family,
            left=a,
            right=b,
            scope=scope,
            metric=m,
            unit="pp" if scale == 100 else m,
        )
        for j, t in enumerate(tasks):
            detail.append(
                dict(
                    **key,
                    task=t,
                    left_mean=l[j].mean(),
                    right_mean=r[j].mean(),
                    delta=y[j]
                )
            )
        for k, dd, nn in zip(u, d, n):
            groups.append(
                dict(
                    **key,
                    database=k,
                    tasks=nn,
                    delta=dd / nn,
                    without=(d.sum() - dd) / (len(y) - nn) if g > 1 else ""
                )
            )
        lo, hi = boot(d, n) if g > 1 else ("", "")
        tl, th = np.quantile(rng.choice(y, (50000, len(y))).mean(1), [0.025, 0.975])
        pos = sum(y > 1e-10)
        neg = sum(y < -1e-10)
        ptask = binomtest(pos, pos + neg).pvalue if pos + neg else 1.0
        results.append(
            dict(
                **key,
                tasks=len(y),
                databases=g,
                left_mean=l.mean(),
                right_mean=r.mean(),
                delta=y.mean(),
                seed_sd=mat.mean(0).std(ddof=1),
                rep1=mat.mean(0)[0],
                rep2=mat.mean(0)[1],
                rep3=mat.mean(0)[2],
                cluster_lo=lo,
                cluster_hi=hi,
                p=test(d) if g > 1 else "",
                holm="",
                task_lo=tl,
                task_hi=th,
                positive=pos,
                negative=neg,
                task_sign_p=ptask,
                task_holm=""
            )
        )
        if family == "main" and scale == 100:
            for margin in [2, 3, 5]:
                pl = test(d + margin * n, "greater")
                ph = test(d - margin * n, "less")
                bounds.append(
                    dict(
                        **dict(key, family="bounds_" + str(margin)),
                        margin=margin,
                        delta=y.mean(),
                        noninferiority_p=pl,
                        upper_p=ph,
                        tost_p=max(pl, ph),
                        ni_holm="",
                        tost_holm=""
                    )
                )

    for a, b in [
        ("shared", "local"),
        ("group", "task"),
        ("group", "random"),
        ("shared_task", "shared_lib"),
        ("local_task", "local_lib"),
        ("shared_task", "local_task"),
    ]:
        for scope in ["39", "35"]:
            for m in ["acc", "ba", "auc"]:
                compare(
                    "main" if a in ["shared", "group"] else "fusion", a, b, m, scope
                )
        if a in ("shared", "group"):
            for k in ["EHE", "KIMORE", "UIPRMD"]:
                compare("regression", a, b, "mae", k)
    for k in ["IRDS", "KIMORE", "UIPRMD"]:
        for m in ["auc"] if k == "IRDS" else ["auc", "rho"]:
            compare("transfer", "transfer_aligned", "transfer_raw", m, k)
    base = read(files[2])
    p.require(
        len(base) == 219 and len({(r["dataset"], int(r["fold"])) for r in base}) == 219,
        "public fold coverage",
    )
    p.require(set(base[0]) == {"dataset", "fold", *MODELS}, "baseline columns")
    eligible = {
        t
        for ar, m, t in v
        if ar == "shared" and m == "acc" and library(t) not in ("IRDS", "KIMORE")
    }
    p.require(
        len(eligible) == 25 and sum(r["dataset"] in eligible for r in base) == 149,
        "comparison set",
    )
    for model in base[0]:
        if model in ("dataset", "fold"):
            continue
        ref = {}
        for row in base:
            t = row["dataset"]
            if t in eligible:
                x = float(row[model])
                p.require(0 <= x <= 1, "invalid public accuracy")
                ref.setdefault(t, []).append(x)
        p.require(set(ref) == eligible, "missing public tasks")
        compare(
            "external",
            "shared_task",
            model,
            "acc",
            "25",
            {t: np.mean(z) for t, z in ref.items()},
        )
    matched = []
    for arm in [
        "local",
        "local_lib",
        "local_task",
        "shared",
        "shared_lib",
        "shared_task",
    ]:
        scores = np.mean([val(arm, "acc", t) for t in sorted(eligible)], axis=0) * 100
        matched.append(dict(arm=arm, mean=scores.mean(), sample_sd=scores.std(ddof=1)))
    out.mkdir(parents=True, exist_ok=False)
    write(out, "matched25", matched)
    write(
        out,
        "inputs",
        [
            dict(path=p0.name, sha256=hashlib.sha256(p0.read_bytes()).hexdigest())
            for p0 in files
        ],
    )
    holm(results, "p", "holm")
    holm(results, "task_sign_p", "task_holm")
    holm(bounds, "noninferiority_p", "ni_holm")
    holm(bounds, "tost_p", "tost_holm")
    for name, data in [
        ("results", results),
        ("margins", bounds),
        ("database", groups),
        ("tasks", detail),
    ]:
        write(out, name, data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--heads", default=p.OUTPUT / "heads" / "tasks.csv", type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", default=p.OUTPUT / "paired", type=Path)
    args = parser.parse_args()
    analyze(args.metrics, args.heads, args.baseline, args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
