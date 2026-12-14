import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import train


class LodoError(Exception):
    pass


def _spearman(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    if len(y) < 3 or np.allclose(y, y[0]) or np.allclose(s, s[0]):
        return float("nan")

    def rank(v):
        o = v.argsort(kind="mergesort")
        r = np.empty(len(v), float)
        r[o] = np.arange(1, len(v) + 1)
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        sr = np.zeros(len(cnt))
        np.add.at(sr, inv, r)
        return (sr / cnt)[inv]

    ry, rs = (rank(y), rank(s))
    if ry.std() == 0 or rs.std() == 0:
        return float("nan")
    return float(np.corrcoef(ry, rs)[0, 1])


def _auc_bin(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    o = s.argsort(kind="mergesort")
    r = np.empty(len(s), float)
    r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sr = np.zeros(len(cnt))
    np.add.at(sr, inv, r)
    r = (sr / cnt)[inv]
    return float(
        (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())
    )


def _build_tasks(data_dir):
    names = sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".npz"))
    return (names, {n: train.TaskInfo(data_dir, n) for n in names})


def run_lodo(args):
    names, tinfo = _build_tasks(args.data)
    libs = {n: n.split("_")[0] for n in names}
    if args.hold not in set(libs.values()):
        raise LodoError(
            "--hold %s 不在数据 library 中: %s"
            % (args.hold, sorted(set(libs.values())))
        )
    tr_names = [n for n in names if libs[n] != args.hold]
    te_names = [n for n in names if libs[n] == args.hold]
    if not tr_names or not te_names:
        raise LodoError(
            "留出后训练/评估任务为空: tr=%d te=%d" % (len(tr_names), len(te_names))
        )
    train.set_deterministic(args.seed, det=not args.no_det)
    train_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, rank, A = ({}, {}, {})
    for n in tr_names:
        ti = tinfo[n]
        X[n] = train.build_inputs(ti, train.Geo(ti, ti.raw), args.inp).to(train_dev)
        rank[n] = torch.from_numpy(train.pct_rank(ti.y)).to(train_dev)
        A[n] = train.adjacency(ti.J, ti.edges).to(train_dev)
    XE, AE = ({}, {})
    for n in te_names:
        ti = tinfo[n]
        XE[n] = train.build_inputs(ti, train.Geo(ti, ti.raw), args.inp).to(train_dev)
        AE[n] = train.adjacency(ti.J, ti.edges).to(train_dev)
    model = train.MotionNetwork(
        [1],
        cin={"pos": 3, "rel": 9, "pt": 10}[args.inp],
        w=args.width,
        dz=args.width,
        drop=args.drop,
        enc=args.enc,
        n_dom=0,
        n_axis=0,
    ).to(train_dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    bs = args.batch
    steps = sum(int(np.ceil(len(tinfo[n].y) / bs)) for n in tr_names)
    total = max(1, steps * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total, pct_start=0.1
    )
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        model.train()
        for i in rng.permutation(len(tr_names)):
            n = tr_names[i]
            ti = tinfo[n]
            pr = rng.permutation(len(ti.y))
            for s in range(0, len(pr), bs):
                b = pr[s : s + bs]
                if len(b) < 2:
                    continue
                xb = X[n][b]
                if not args.no_aug:
                    xb = train.augment(xb)
                out = model(xb, 0, A[n], 0, None).squeeze(1)
                loss = F.huber_loss(out, rank[n][b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
        if args.verbose:
            print("      ep %d/%d" % (ep + 1, args.epochs), flush=True)
    model.eval()
    folds, per_task, preds = ([], {}, {})
    with torch.no_grad():
        for n in te_names:
            ti = tinfo[n]
            XE[n] = XE[n].to(train_dev)
            for k in range(ti.n_folds):
                idx = np.where(ti.test[k])[0]
                if len(idx) < 2:
                    continue
                score = model(XE[n][idx], 0, AE[n], 0, None).squeeze(1).cpu().numpy()
                y = ti.y[idx]
                d = {"task": n, "fold": int(k), "n": int(len(idx))}
                if ti.clf:
                    d["auc"] = _auc_bin(y, score) if ti.n_classes == 2 else float("nan")
                else:
                    d["rho"] = _spearman(y, score)
                folds.append(d)
                preds["%s__f%d__idx" % (n, k)] = idx.astype(np.int32)
                preds["%s__f%d__out" % (n, k)] = score.astype(np.float32)
    by = {}
    for d in folds:
        by.setdefault(d["task"], []).append(d)
    for n, ds in by.items():
        if "_clf_" in n:
            v = [x["auc"] for x in ds if x.get("auc") == x.get("auc")]
            per_task[n] = {
                "auc": float(np.mean(v)) if v else float("nan"),
                "n_folds": len(ds),
            }
        else:
            v = [x["rho"] for x in ds if x.get("rho") == x.get("rho")]
            per_task[n] = {
                "rho": float(np.mean(v)) if v else float("nan"),
                "n_folds": len(ds),
            }
    clf = [
        v["auc"]
        for v in per_task.values()
        if isinstance(v.get("auc"), float) and v["auc"] == v["auc"]
    ]
    reg = [
        v["rho"]
        for v in per_task.values()
        if isinstance(v.get("rho"), float) and v["rho"] == v["rho"]
    ]
    summary = {
        "n_clf_tasks": len([n for n in per_task if "_clf_" in n]),
        "n_reg_tasks": len([n for n in per_task if "_reg_" in n]),
        "auc_task_equal": float(np.mean(clf)) if clf else float("nan"),
        "rho_median": float(np.median(reg)) if reg else float("nan"),
        "hold": args.hold,
    }
    return (
        preds,
        {
            "folds": folds,
            "per_task": per_task,
            "summary": summary,
            "metadata": {
                "mode": "lodo",
                "hold": args.hold,
                "data": os.path.abspath(args.data),
            },
        },
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="E6/E7 LODO（复用 train.py 组件）")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--mode", choices=["lodo", "joint"], default="lodo")
    ap.add_argument("--hold", default=None, help="留出库：IRDS/KIMORE/UIPRMD/REHAB")
    ap.add_argument("--enc", choices=["gcn", "set"], default="gcn")
    ap.add_argument("--inp", choices=["pt", "rel"], default="pt")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--no-det", action="store_true")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    try:
        if args.mode == "joint":
            if not (args.data and args.out and args.job_id):
                raise LodoError("joint 模式需要 --data/--out/--job-id")
            av = [
                "--data",
                args.data,
                "--out",
                args.out,
                "--job-id",
                args.job_id,
                "--enc",
                args.enc,
                "--inp",
                args.inp,
                "--width",
                str(args.width),
                "--epochs",
                str(args.epochs),
                "--seed",
                str(args.seed),
                "--head",
                "group",
                "--film",
                "group",
            ]
            if args.no_det:
                av.append("--no-det")
            if args.verbose:
                av.append("--verbose")
            return int(train.main(av))
        if not (args.data and args.out and args.job_id and args.hold):
            raise LodoError("lodo 模式需要 --data/--out/--job-id/--hold")
        import time

        t0_srv = train._srv_now()
        t0 = time.time()
        preds, metrics = run_lodo(args)
        job_dir = os.path.join(args.out, args.job_id)
        os.makedirs(job_dir, exist_ok=False)
        np.savez_compressed(os.path.join(job_dir, "preds.npz"), **preds)
        with open(
            os.path.join(job_dir, "metrics.json"), "w", encoding="utf-8", newline="\n"
        ) as f:
            json.dump(metrics, f, ensure_ascii=False, indent=1)
        pt = {}
        for t, m in metrics["per_task"].items():
            d = {"n_folds": int(m.get("n_folds", 0)), "fold_protocol": "LODO"}
            if "_clf_" in t:
                d["auc"] = m.get("auc")
            else:
                d["rho"] = m.get("rho")
            pt[t] = d
        with open(
            os.path.join(job_dir, "per_task_final.json"),
            "w",
            encoding="utf-8",
            newline="\n",
        ) as f:
            json.dump({"tasks": pt}, f, ensure_ascii=False, indent=1)
        names, _ = _build_tasks(args.data)
        data_fp, fold_fp = train.data_and_fold_fingerprints(args.data, names)
        tasks_eval = len(metrics["per_task"])
        cells = len(metrics["folds"])
        fold_ids = len({int(f["fold"]) for f in metrics["folds"]})
        all_tasks = len(names)
        meta = train.build_meta(
            args,
            job_dir,
            t0,
            0,
            data_fp,
            fold_fp,
            fold_ids,
            all_tasks,
            start_srv=t0_srv,
            evaluated_cells=cells,
        )
        meta["data"]["evaluated_tasks"] = tasks_eval
        meta["run_kind"] = "lodo"
        meta["config"]["hold"] = args.hold
        with open(
            os.path.join(job_dir, "run.meta.json"), "w", encoding="utf-8", newline="\n"
        ) as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(
            "saved %s (hold=%s, tasks=%d, folds=%d, det=%s)"
            % (
                job_dir,
                args.hold,
                len(metrics["per_task"]),
                len(metrics["folds"]),
                not args.no_det,
            )
        )
        return 0
    except (LodoError, train.TrainError) as e:
        sys.stderr.write("ERROR: %s\n" % e)
        return 2


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        data = os.path.join(td, "data")
        os.makedirs(data)
        rng = np.random.default_rng(0)
        for lib, J, D, T in (("L1", 3, 3, 8), ("L2", 3, 3, 8)):
            for i, clf in enumerate((True, False)):
                name = "%s_%s_X%d" % (lib, "clf" if clf else "reg", i)
                N = 10
                X = rng.normal(size=(N, J, D, T)).astype(np.float32)
                y = (rng.integers(0, 2, N) if clf else rng.normal(size=N)).astype(
                    np.int64 if clf else np.float32
                )
                test = np.zeros((2, N), bool)
                test[0, :4] = True
                test[1, 4:8] = True
                np.savez(
                    os.path.join(data, name + ".npz"),
                    X=X,
                    y=y,
                    test=test,
                    subj=np.array(["s%d" % i for i in range(N)]),
                    **{"classes": np.array(["a", "b"])} if clf else {},
                )
                json.dump(
                    {
                        "kinematic_tree": [[0, 1, 2]],
                        "score_range": [0, 10] if not clf else None,
                    },
                    open(os.path.join(data, name + ".json"), "w"),
                )
        out = os.path.join(td, "out")
        argv = [
            "--data",
            data,
            "--out",
            out,
            "--job-id",
            "st",
            "--hold",
            "L2",
            "--epochs",
            "1",
            "--width",
            "8",
            "--batch",
            "8",
            "--verbose",
        ]
        rc = main(argv)
        if rc != 0:
            print("selftest lodo rc=%d FAIL" % rc)
            return 1
        p = os.path.join(out, "st", "preds.npz")
        m = os.path.join(out, "st", "metrics.json")
        ok = os.path.isfile(p) and os.path.isfile(m)
        if ok:
            with np.load(p, allow_pickle=False) as z:
                keys = [k for k in z.files if "out" in k]
                ok = len(keys) >= 2 and all(np.isfinite(z[k]).all() for k in keys)
            mm = json.load(open(m, encoding="utf-8"))
            ok = ok and mm["summary"]["hold"] == "L2" and ("folds" in mm)
        print("selftest lodo: preds+metrics structure %s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
