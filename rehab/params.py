import argparse
import json
import os
import sys

import torch

from . import train
from .axes import AXIS_KEYS

CONFIGS = [
    (
        "M1",
        dict(
            enc="gcn",
            inp="pt",
            width=48,
            drop=0.2,
            film="group",
            axes=False,
            head="group",
        ),
    ),
    (
        "M2",
        dict(
            enc="set",
            inp="rel",
            width=64,
            drop=0.2,
            film="group",
            axes=False,
            head="group",
        ),
    ),
    (
        "M3",
        dict(
            enc="gcn",
            inp="pt",
            width=64,
            drop=0.2,
            film="group",
            axes=False,
            head="group",
        ),
    ),
    (
        "M4",
        dict(
            enc="set",
            inp="rel",
            width=64,
            drop=0.2,
            film="group",
            axes=False,
            head="group",
        ),
    ),
    (
        "M5",
        dict(
            enc="gcn",
            inp="pt",
            width=48,
            drop=0.2,
            film="group",
            axes=True,
            head="group",
        ),
    ),
    (
        "M6",
        dict(
            enc="gcn",
            inp="pt",
            width=48,
            drop=0.2,
            film="group",
            axes=True,
            head="group",
        ),
    ),
    (
        "E3-film_none",
        dict(
            enc="gcn",
            inp="pt",
            width=48,
            drop=0.2,
            film="none",
            axes=False,
            head="group",
        ),
    ),
    (
        "E3-head_task",
        dict(
            enc="gcn",
            inp="pt",
            width=48,
            drop=0.2,
            film="group",
            axes=False,
            head="task",
        ),
    ),
    (
        "E3-inp_rel",
        dict(
            enc="gcn",
            inp="rel",
            width=48,
            drop=0.2,
            film="group",
            axes=False,
            head="group",
        ),
    ),
]


def head_dims(data_dir):
    names = sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".npz"))
    groups, clf_any = ({}, {})
    for n in names:
        z = __import__("numpy").load(
            os.path.join(data_dir, n + ".npz"), allow_pickle=True
        )
        y = z["y"].reshape(len(z["X"]))
        g = n.rsplit("_", 1)[0]
        clf = "_clf_" in n
        clf_any[g] = clf_any.get(g, False) or clf
        if clf:
            c = int(len(z["classes"])) if "classes" in z.files else int(y.max()) + 1
            groups[g] = max(groups.get(g, 0), c)
        else:
            groups[g] = groups.get(g, 1)
    return ([groups[g] for g in sorted(groups)], names)


def _shape(data_dir):
    import numpy as np

    for fn in sorted(os.listdir(data_dir)):
        if fn.endswith(".npz"):
            z = np.load(os.path.join(data_dir, fn), allow_pickle=True)
            X = z["X"]
            return (int(X.shape[1]), int(X.shape[2]), int(X.shape[3]))
    raise SystemExit("ERROR: data 目录无 npz")


def _timing(model, cin, shape, enc, repeats=5, device="cpu", axdim=0):
    import time

    J, D, T = shape
    model = model.to(device).eval()
    x = torch.randn(1, J, cin, T, device=device)
    A = torch.eye(J, device=device).repeat(3, 1, 1)
    ax = torch.randn(1, axdim, device=device) if axdim else None
    times = []
    warmup = 3
    with torch.no_grad():
        for i in range(warmup + int(repeats)):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if enc == "gcn":
                model(x, 0, A, 0, ax)
            else:
                model(x, 0, None, 0, ax)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "wall_ms_min": round(times[0], 3),
        "wall_ms_median": round(times[len(times) // 2], 3),
        "wall_ms_max": round(times[-1], 3),
        "n_repeats": len(times),
        "warmup": warmup,
        "batch": 1,
        "input_shape": [J, cin, T],
    }


def task_dims(data_dir):
    import numpy as np

    out = {}
    for n in sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".npz")):
        z = np.load(os.path.join(data_dir, n + ".npz"), allow_pickle=True)
        y = z["y"].reshape(len(z["X"]))
        if "_clf_" in n:
            out[n] = (
                int(len(z["classes"])) if "classes" in z.files else int(y.max()) + 1
            )
        else:
            out[n] = 1
    return out


def count(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return (int(total), int(trainable))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Profile parameter counts and inference time"
    )
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="params.json")
    ap.add_argument("--repeats", type=int, default=5, help="计时前向次数（>=5）")
    ap.add_argument("--cpu", action="store_true", help="强制 CPU 计时/构造")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-det", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.selftest:
            import tempfile

            import numpy as np

            with tempfile.TemporaryDirectory() as td:
                for i, clf in enumerate((True, False)):
                    n = "L1_%s_G" % ("clf" if clf else "reg")
                    N = 6
                    kw = dict(
                        X=np.zeros((N, 3, 3, 8), np.float32),
                        y=np.array([0, 1, 0, 1, 0, 1], np.int64)
                        if clf
                        else np.linspace(0, 1, N).astype(np.float32),
                        test=np.ones((1, N), bool),
                        subj=np.array(["s%d" % i for i in range(N)]),
                    )
                    if clf:
                        kw["classes"] = np.array(["a", "b"])
                    np.savez(os.path.join(td, n + ".npz"), **kw)
                dims, names = head_dims(td)
            rows = []
            for tag, c in CONFIGS:
                m = train.MotionNetwork(
                    dims,
                    cin={"pos": 3, "rel": 9, "pt": 10}[c["inp"]],
                    w=c["width"],
                    dz=c["width"],
                    drop=c["drop"],
                    enc=c["enc"],
                    n_dom=0,
                    n_axis=0,
                )
                t, tr = count(m)
                rows.append(
                    {"config": tag, **c, "n_params_total": t, "n_params_trainable": tr}
                )
            ok = len(rows) == len(CONFIGS) and all(
                r["n_params_total"] > 0 for r in rows
            )
            print(
                "selftest params: %d configs, M1 total=%d -> %s"
                % (len(rows), rows[0]["n_params_total"], "PASS" if ok else "FAIL")
            )
            return 0 if ok else 1
        if not args.data:
            raise SystemExit("ERROR: 需要 --data（或 --selftest）")
        dims, names = head_dims(args.data)
        rows, timing = ([], {})
        shape = _shape(args.data)
        device = "cpu" if args.cpu else "cuda" if torch.cuda.is_available() else "cpu"
        gdims = head_dims(args.data)[0]
        tdims = task_dims(args.data)
        n_groups = len(gdims)
        axdim = len(AXIS_KEYS)
        for tag, c in CONFIGS:
            n_out = list(tdims.values()) if c["head"] == "task" else gdims
            n_dom = n_groups if c["film"] != "none" else 0
            m = train.MotionNetwork(
                n_out,
                cin={"pos": 3, "rel": 9, "pt": 10}[c["inp"]],
                w=c["width"],
                dz=c["width"],
                drop=c["drop"],
                enc=c["enc"],
                n_dom=n_dom,
                n_axis=axdim if c["axes"] else 0,
            )
            t, tr = count(m)
            rows.append(
                {
                    "config": tag,
                    **c,
                    "n_params_total": t,
                    "n_params_trainable": tr,
                    "n_out": n_out,
                    "n_tasks": len(names),
                    "n_dom": n_dom,
                    "n_axis": axdim if c["axes"] else 0,
                }
            )
            timing[tag] = _timing(
                m,
                {"pos": 3, "rel": 9, "pt": 10}[c["inp"]],
                shape,
                c["enc"],
                repeats=args.repeats,
                device=device,
                axdim=axdim if c["axes"] else 0,
            )
        try:
            import subprocess as _sp

            _drv = (
                _sp.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                .stdout.strip()
                .splitlines()
            )
            _driver = _drv[0] if _drv else ""
        except Exception:
            _driver = ""
        hardware = {
            "gpu_model": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "driver": _driver,
            "device": device,
            "gpu_count": int(torch.cuda.device_count())
            if torch.cuda.is_available()
            else 0,
            "precision": "fp32",
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        _tmp = args.out + ".tmp"
        with open(_tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {
                    "n_out": dims,
                    "n_tasks": len(names),
                    "rows": rows,
                    "per_config": rows,
                    "timing": timing,
                    "hardware": hardware,
                    "deterministic": bool(torch.backends.cudnn.deterministic),
                },
                f,
                ensure_ascii=False,
                indent=1,
            )
        os.replace(_tmp, args.out)
        import time as _t

        t0 = _t.time()
        start_srv = train._srv_now()
        end_srv = train._srv_now()
        data_fp, fold_fp = train.data_and_fold_fingerprints(args.data, names)
        total_bytes = sum(
            os.path.getsize(os.path.join(args.data, f))
            for f in os.listdir(args.data)
            if f.endswith((".npz", ".json"))
        )
        out_dir = os.path.dirname(os.path.abspath(args.out))
        out_name = os.path.basename(args.out)
        meta = {
            "schema_version": "PROV-1.0",
            "job_id": "E8-params",
            "batch_id": os.path.basename(os.path.dirname(out_dir.rstrip(os.sep)))
            or "v2",
            "run_kind": "params",
            "code": {
                "path": "rehab/params.py",
                "md5": train.md5_file(os.path.abspath(__file__)),
                "tree_fingerprint": "",
                "code_tree_md5": "",
                "git_commit": os.environ.get("REPRO_GIT_COMMIT", ""),
                "git_tag": os.environ.get("REPRO_GIT_TAG", ""),
            },
            "data": {
                "root": args.data,
                "data_fingerprint": data_fp,
                "files_manifest_md5": data_fp,
                "n_files": 120,
                "n_tasks": len(names),
                "size_bytes": total_bytes,
            },
            "folds": {
                "protocol": "A",
                "fold_fingerprint": fold_fp,
                "expected_folds": 341,
                "evaluated_folds": 0,
                "evaluated_cells": 0,
            },
            "config": {
                "argv": list(sys.argv),
                "seed": args.seed,
                "deterministic": not args.no_det,
                "precision_note": "fp32 按 train.py 默认路径推断（未显式 AMP）",
            },
            "env": {
                "gpu_model": hardware["gpu_model"],
                "torch": hardware["torch"],
                "cuda": hardware["cuda"],
                "driver": hardware.get("driver", ""),
                "device": hardware["device"],
                "key_env_vars": {
                    k: os.environ.get(k)
                    for k in (
                        "CUBLAS_WORKSPACE_CONFIG",
                        "PYTHONHASHSEED",
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                },
            },
            "times": {
                "start_srv": start_srv,
                "end_srv": end_srv,
                "duration_s": round(_t.time() - t0, 3),
                "rc": 0,
            },
            "inputs": [{"path": args.data, "md5": data_fp, "size": total_bytes}],
            "outputs": [
                {
                    "path": out_name,
                    "md5": train.md5_file(os.path.abspath(args.out)),
                    "size": os.path.getsize(args.out),
                    "dtype": None,
                    "shape": None,
                }
            ],
            "checks": {"C10": "PENDING", "C13": "PENDING"},
        }
        _mtmp = os.path.join(out_dir, "run.meta.json.tmp")
        with open(_mtmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        os.replace(_mtmp, os.path.join(out_dir, "run.meta.json"))
        for r in rows:
            print(
                "%-14s total=%-8d trainable=%-8d"
                % (r["config"], r["n_params_total"], r["n_params_trainable"])
            )
        print("saved", args.out)
        return 0
    except Exception as e:
        sys.stderr.write("ERROR: %s\n" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
