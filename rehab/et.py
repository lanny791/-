import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XL = os.path.dirname(HERE)
MANIFEST = os.path.join(XL, "configs", "dataset.json")


class ETError(Exception):
    pass


def _srv_now():
    v = os.environ.get("REPRO_SRV_TIME", "").strip()
    if v:
        return v if v.startswith("SRV") else "SRV " + v
    try:
        import subprocess

        r = subprocess.run(
            ["date", "+SRV %Y-%m-%d %H:%M:%S %Z"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "SRV ?"


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def et_features(X):
    N, J, D, T = X.shape
    P = X.copy()
    k = min(D, 3)
    root = P[:, :1, :k, :].copy()
    P[:, :, :k, :] -= root
    S = np.concatenate([P.reshape(N, J * D, T), root.reshape(N, k, T)], 1)
    V = np.diff(S, axis=2)
    q = np.percentile(S, [10, 50, 90], axis=2)
    idx = np.linspace(0, T - 1, 8).round().astype(int)
    F = [
        S.mean(2),
        S.std(2),
        S.min(2),
        S.max(2),
        S.max(2) - S.min(2),
        q[0],
        q[1],
        q[2],
        np.abs(V).mean(2),
        V.std(2),
        S[:, :, idx].reshape(N, -1),
    ]
    return np.nan_to_num(np.concatenate(F, 1).astype(np.float32))


def load_info(data_dir):
    names = sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".npz"))
    info = {}
    for n in names:
        z = np.load(os.path.join(data_dir, n + ".npz"), allow_pickle=True)
        s = np.array([str(x).strip() for x in z["subj"]])
        if not (len(s) and all(len(x) and x.lower() not in ("nan", "none") for x in s)):
            s = np.array(["x"] * len(s), dtype=object)
            for k in range(len(z["test"])):
                s[z["test"][k]] = "fold%d" % k
        info[n] = dict(
            lib=n.split("_")[0],
            subj=s.astype(str),
            test=z["test"],
            y=z["y"].reshape(len(z["X"])),
            clf="_clf_" in n,
            X=z["X"].astype(np.float32),
        )
    return (names, info)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ExtraTrees")
    ap.add_argument("--data", required=True)
    ap.add_argument(
        "--out", required=True, help="输出 npz（如 <batch>/E2-et/et_preds.npz）"
    )
    ap.add_argument(
        "--folds", type=int, default=8, help="每任务最大折数（官方折数上限 8）"
    )
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument(
        "--split",
        choices=["task", "lib"],
        default="task",
        help="Subject exclusion by task or by dataset",
    )
    ap.add_argument("--tasks", type=int, default=None, help="只跑前 N 任务")
    t0 = time.time()
    args = ap.parse_args(argv)
    try:
        if not os.path.isdir(args.data):
            raise ETError("--data 不存在: %s" % args.data)
        names, info = load_info(args.data)
        if args.tasks:
            names = names[: args.tasks]
        lib_fold_subj = {}
        for n, d in info.items():
            for k in range(len(d["test"])):
                lib_fold_subj.setdefault((d["lib"], k), set()).update(
                    d["subj"][d["test"][k]].tolist()
                )
        out, covered, expected = ({}, 0, 0)
        t0 = time.time()
        for n in names:
            d = info[n]
            F = et_features(d["X"])
            y = d["y"]
            C = int(y.max()) + 1 if d["clf"] else 1
            for k in range(min(args.folds, len(d["test"]))):
                expected += 1
                if len(d["test"]) <= k:
                    continue
                S = (
                    lib_fold_subj.get((d["lib"], k), set())
                    if args.split == "lib"
                    else set(d["subj"][d["test"][k]].tolist())
                )
                tr = np.array([i for i in range(len(y)) if d["subj"][i] not in S], int)
                te = np.where(d["test"][k])[0]
                if len(te) < 2 or len(tr) < 10:
                    continue
                if d["clf"]:
                    from sklearn.ensemble import ExtraTreesClassifier

                    m = ExtraTreesClassifier(
                        args.trees,
                        max_features="sqrt",
                        class_weight="balanced",
                        n_jobs=args.jobs,
                        random_state=k,
                    )
                    m.fit(F[tr], y[tr].astype(int))
                    o = np.zeros((len(te), C), np.float32)
                    o[:, m.classes_.astype(int)] = m.predict_proba(F[te])
                else:
                    from sklearn.ensemble import ExtraTreesRegressor

                    m = ExtraTreesRegressor(
                        args.trees, max_features=0.3, n_jobs=args.jobs, random_state=k
                    )
                    m.fit(F[tr], y[tr].astype(float))
                    o = m.predict(F[te]).reshape(-1, 1).astype(np.float32)
                out["%s__f%d__idx" % (n, k)] = te.astype(np.int32)
                out["%s__f%d__out" % (n, k)] = o
                covered += 1
            print("  %-28s done (%.0fs)" % (n, time.time() - t0), flush=True)
        if args.tasks is None and covered != expected:
            raise ETError("ET 折覆盖不足：%d/%d" % (covered, expected))
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez_compressed(args.out, **out)
        meta = {
            "schema_version": "PROV-1.0",
            "job_id": "E2-et",
            "batch_id": "v2",
            "run_kind": "et",
            "argv": list(sys.argv),
            "code": {"path": "rehab/et.py", "md5": md5_file(os.path.abspath(__file__))},
            "data": {
                "root": args.data,
                "n_tasks": len(names),
                "data_fingerprint": hashlib.md5(
                    "\n".join(
                        md5_file(os.path.join(args.data, n)) + "  " + n
                        for n in sorted(os.listdir(args.data))
                        if n.endswith((".json", ".npz"))
                    ).encode()
                ).hexdigest(),
            },
            "folds": {
                "protocol": "A",
                "expected_folds": expected,
                "evaluated_folds": covered,
            },
            "config": {"effective_config": vars(args), "seed": "fold-index"},
            "env": {
                "host": platform.node(),
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
            "times": {
                "start_srv": _srv_now(),
                "duration_s": round(time.time() - t0, 1),
                "rc": 0,
            },
            "inputs": [{"path": args.data, "n_tasks": len(names)}],
            "outputs": [
                {
                    "path": os.path.basename(args.out),
                    "md5": md5_file(args.out),
                    "size": os.path.getsize(args.out),
                }
            ],
            "checks": {
                "C05": "PASS" if covered == expected else "FAIL",
                "classification_space": "probability",
            },
        }
        mp = os.path.splitext(os.path.abspath(args.out))[0] + ".meta.json"
        with open(mp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(
            "saved %s (%d/%d folds) + %s"
            % (args.out, covered, expected, os.path.basename(mp))
        )
        return 0
    except ETError as e:
        sys.stderr.write("ERROR: %s\n" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
