import argparse
import json
import math
import os
import sys

import numpy as np


class StatsError(Exception):
    pass


def sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def paired(a, b):
    ts = [t for t in a if t in b]
    if not ts:
        raise StatsError("两套结果没有共同任务")
    d = np.array([a[t] - b[t] for t in ts], float)
    wins, losses = (int((d > 0).sum()), int((d < 0).sum()))
    return dict(
        n=len(ts),
        delta=float(d.mean()),
        win=wins,
        loss=losses,
        p=sign_p(wins, losses),
        diffs=d.tolist(),
    )


def holm(ps, m=None):
    ps = [float(x) for x in ps]
    k = len(ps)
    if m is None:
        m = k
    m = int(m)
    if m < k:
        raise StatsError("Holm 家族大小 m=%d 小于传入 p 值个数 %d" % (m, k))
    order = sorted(range(k), key=lambda i: ps[i])
    adj, run = ([0.0] * k, 0.0)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def tost(d, margin):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return (float("nan"), float("nan"), float("nan"))
    se = d.std(ddof=1) / math.sqrt(n)
    if not np.isfinite(se) or se == 0:
        return (0.0, 0.0, 0.0)
    m = d.mean()
    p_low = 1 - norm_cdf((m + margin) / se)
    p_high = 1 - norm_cdf((margin - m) / se)
    return (float(p_low), float(p_high), float(max(p_low, p_high)))


def load_metric(path, metric, expected_folds=None):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and isinstance(d.get("tasks"), dict):
        d = d["tasks"]
    out = {}
    for t, v in d.items():
        if not isinstance(v, dict) or metric not in v:
            continue
        val = v[metric]
        if isinstance(val, (int, float)) and val == val:
            out[t] = float(val)
    if not out:
        raise StatsError("%s 没有任务级 %s 数值" % (path, metric))
    for name, row in d.items():
        if not isinstance(row, dict) or row.get("fold_protocol") != "A_341":
            raise StatsError(f"{name} requires the A_341 protocol")
        folds = row.get("n_folds")
        if folds not in (5, 6, 7, 8):
            raise StatsError(f"{name} has an invalid fold count")
        if expected_folds is not None and folds != expected_folds:
            raise StatsError(f"{name} requires {expected_folds} folds")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired task-level statistics")
    ap.add_argument("--ours")
    ap.add_argument("--baseline")
    ap.add_argument(
        "--metric", default="acc", choices=["acc", "bal", "ba", "auc", "mae"]
    )
    ap.add_argument("--out")
    ap.add_argument(
        "--margins", default="2,3,5", help="TOST 边界（点）；按 100 点量纲/百分比"
    )
    ap.add_argument("--holm-m", type=int, default=9, help="Holm 家族大小（主比较 m=9）")
    ap.add_argument(
        "--expected-folds", type=int, default=None, help="要求同折集（5/8）"
    )
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        p = sign_p(27, 12)
        ok1 = abs(p - 0.023703) < 5e-07
        h = holm([0.01, 0.04, 0.03])
        ok2 = all((h[i] <= h[j] for i, j in [(0, 1), (0, 2), (2, 1)]))
        ok2b = abs(holm([0.01], m=9)[0] - 0.09) < 1e-12
        import tempfile

        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            json.dump(
                {
                    "A": {"acc": 0.5, "n_folds": 5, "fold_protocol": "A_341"},
                    "B": {"acc": 0.6, "n_folds": 8, "fold_protocol": "other"},
                },
                f,
            )
            mp = f.name
        try:
            load_metric(mp, "acc")
            ok2c = False
        except StatsError:
            ok2c = True
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as f2:
            json.dump({"A": {"acc": 0.5, "n_folds": 3, "fold_protocol": "A_341"}}, f2)
            mp2 = f2.name
        try:
            load_metric(mp2, "acc")
            ok2d = False
        except StatsError:
            ok2d = True
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as f3:
            json.dump(
                {"A": {"acc": 0.5, "n_folds": 5}, "B": {"acc": 0.6, "n_folds": 8}}, f3
            )
            mp3 = f3.name
        try:
            load_metric(mp3, "acc")
            ok2e = False
        except StatsError:
            ok2e = True
        finally:
            os.unlink(mp3)
        d = np.array([0.01, -0.02, 0.0, 0.015, -0.005])
        _, _, pt = tost(d, 0.02)
        _, _, pt2 = tost(d, 0.05)
        ok3 = pt2 <= pt
        print("selftest sign_p(27,12)=%.9f (expect 0.023703) -> %s" % (p, ok1))
        print(
            "selftest holm monotone -> %s; m=9 -> %s; mixed-protocol rejected -> %s; A_341/n_folds=3 rejected -> %s; missing protocol rejected -> %s"
            % (ok2, ok2b, ok2c, ok2d, ok2e)
        )
        print("selftest tost monotone -> %s" % ok3)
        return 0 if ok1 and ok2 and ok2b and ok2c and ok2d and ok2e and ok3 else 1
    if not (args.ours and args.baseline and args.out):
        raise StatsError("需要 --ours/--baseline/--out（或 --selftest）")
    a = load_metric(args.ours, args.metric, args.expected_folds)
    b = load_metric(args.baseline, args.metric, args.expected_folds)
    if a.keys() != b.keys():
        raise StatsError("Mismatched task sets")
    ts = sorted(a)
    if len(ts) < 3:
        raise StatsError("共同任务过少: %d" % len(ts))
    pr = paired(a, b)
    scale = (
        1.0 if max(abs(x) for x in list(a.values()) + list(b.values())) > 1.5 else 0.01
    )
    margins = [float(x) for x in args.margins.split(",")]
    t = {}
    for m in margins:
        p_low, p_high, p_tost = tost(pr["diffs"], m * scale)
        t["%g" % m] = {
            "scale": m * scale,
            "p_low": p_low,
            "p_high": p_high,
            "p_tost": p_tost,
            "equivalent_at_0.05": bool(p_tost < 0.05),
        }
    out = {
        "metric": args.metric,
        "ours": os.path.abspath(args.ours),
        "baseline": os.path.abspath(args.baseline),
        "n_tasks": pr["n"],
        "delta": pr["delta"],
        "win": pr["win"],
        "loss": pr["loss"],
        "p_sign": pr["p"],
        "holm_m": args.holm_m,
        "holm": holm([pr["p"]], m=args.holm_m)[0],
        "tost": t,
        "note": "p 只来自同折集配对任务值；混折集结果禁止使用",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(
        "metric=%s n=%d delta=%+.6f win=%d loss=%d p=%.6f"
        % (args.metric, pr["n"], pr["delta"], pr["win"], pr["loss"], pr["p"])
    )
    for k, v in t.items():
        print(
            "  TOST margin=%s点: p=%.6f %s"
            % (
                k,
                v["p_tost"],
                "→ 等价" if v["equivalent_at_0.05"] else "→ 不能宣称等价",
            )
        )
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StatsError as e:
        sys.stderr.write("ERROR: %s\n" % e)
        sys.exit(2)
