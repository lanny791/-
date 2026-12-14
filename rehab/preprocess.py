import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XL = os.path.dirname(HERE)
MANIFEST = os.path.join(XL, "configs", "dataset.json")
RULES = os.path.join(XL, "configs", "preprocessing.json")


class PreprocessError(Exception):
    pass


def _srv_now():
    v = os.environ.get("REPRO_SRV_TIME", "").strip()
    if v:
        return v if v.startswith("SRV") else "SRV " + v
    try:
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


def md5_arr(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_npy(path):
    return np.load(path, allow_pickle=True)


def fold_key(f):
    s = f[4:]
    return (0, int(s)) if s.isdigit() else (1, s)


def subjects(fold_dir, fold, part):
    y = load_npy(os.path.join(fold_dir, "y_%s_%s.npy" % (part, fold)))
    for name in ("s_%s_%s.npy" % (part, fold), "%s_subjects_%s.npy" % (part, fold)):
        p = os.path.join(fold_dir, name)
        if os.path.exists(p):
            s = load_npy(p)
            if len(s) == len(y):
                return s
    return None


def label_strings(labels, task, rules):
    mode = rules["classes_format"]["mode"]
    if np.issubdtype(np.asarray(labels).dtype, np.floating):
        return np.asarray(labels).astype(str)
    if mode == "strict":
        try:
            return np.asarray(labels, dtype=float).astype(str)
        except (TypeError, ValueError):
            return np.asarray(labels).astype(str)
    if task in set(rules["classes_format"]["float_tasks"]):
        return np.asarray(labels, dtype=float).astype(str)
    return np.asarray(labels).astype(str)


def resolve_shapes(info, raw_shape, task, diag):
    n_joints = int(info["n_joints"])
    n_dim = info.get("n_dim", info.get("dim"))
    if n_dim is None:
        if raw_shape[1] % n_joints != 0:
            raise PreprocessError(
                "%s: 无法推断 n_dim（%d %% %d != 0）" % (task, raw_shape[1], n_joints)
            )
        n_dim = raw_shape[1] // n_joints
        diag.append("info 缺 n_dim/dim，按 raw 形状推断 n_dim=%d" % n_dim)
    n_dim = int(n_dim)
    if raw_shape[1] != n_joints * n_dim:
        raise PreprocessError(
            "%s: raw shape[1]=%d != n_joints*n_dim=%d*%d"
            % (task, raw_shape[1], n_joints, n_dim)
        )
    T = int(raw_shape[2])
    if "length_TS" in info and int(info["length_TS"]) != T:
        raise PreprocessError(
            "%s: raw T=%d != info.length_TS=%d" % (task, T, int(info["length_TS"]))
        )
    return (n_joints, n_dim, T)


def pack(task_dir, task, rules, classes_format):
    info = json.load(open(os.path.join(task_dir, "info.json"), "r", encoding="utf-8"))
    folds = sorted(
        (f for f in os.listdir(task_dir) if f.startswith("fold")), key=fold_key
    )
    if not folds:
        raise PreprocessError("%s: 没有 fold* 目录" % task)
    d0 = os.path.join(task_dir, folds[0])
    f0 = folds[0]
    diag = []
    X = np.concatenate(
        [
            load_npy(os.path.join(d0, "x_train_%s.npy" % f0)),
            load_npy(os.path.join(d0, "x_test_%s.npy" % f0)),
        ]
    )
    y = np.concatenate(
        [
            load_npy(os.path.join(d0, "y_train_%s.npy" % f0)),
            load_npy(os.path.join(d0, "y_test_%s.npy" % f0)),
        ]
    )
    s0 = [subjects(d0, f0, "train"), subjects(d0, f0, "test")]
    if all(v is not None for v in s0):
        subj = np.concatenate(s0).astype(str)
    else:
        subj = np.array([""] * len(y))
        diag.append(
            "fold0 受试者缺失/错位（train=%s test=%s）→ subj 全空"
            % (s0[0] is not None, s0[1] is not None)
        )
    key = {md5_arr(x): i for i, x in enumerate(X)}
    if len(key) != len(X):
        dup = len(X) - len(key)
        raise PreprocessError("%s: 有 %d 个重复样本" % (task, dup))
    test = np.zeros((len(folds), len(X)), bool)
    problems = []
    for k, f in enumerate(folds):
        dk = os.path.join(task_dir, f)
        xte = load_npy(os.path.join(dk, "x_test_%s.npy" % f))
        yte = load_npy(os.path.join(dk, "y_test_%s.npy" % f))
        try:
            idx = np.array([key[md5_arr(x)] for x in xte])
        except KeyError as e:
            raise PreprocessError(
                "%s/%s: 测试样本不在 fold0 样本表中（%s）" % (task, f, e)
            )
        if not (
            label_strings(y[idx], task, rules) == label_strings(yte, task, rules)
        ).all():
            raise PreprocessError("%s/%s: 标签与 fold0 基表不一致" % (task, f))
        test[k, idx] = True
        n_train = len(load_npy(os.path.join(dk, "y_train_%s.npy" % f)))
        if n_train + len(idx) != len(X):
            problems.append("%s: train+test != N" % f)
        ste = subjects(dk, f, "test")
        if ste is None:
            problems.append("%s: subject ids missing or misaligned" % f)
        else:
            tr_subj = set(subj[~test[k]])
            te_subj = set(ste.astype(str))
            if tr_subj & te_subj:
                problems.append(
                    "%s: %d subjects in both train and test"
                    % (f, len(tr_subj & te_subj))
                )
    expected = rules.get("known_problems_expected", {}).get(task, [])
    if problems != expected:
        raise PreprocessError(
            "%s: problems 与 preprocessing.json不一致\n  实际=%r\n  期望=%r"
            % (task, problems, expected)
        )
    n_joints, n_dim, T = resolve_shapes(info, X.shape, task, diag)
    X = X.reshape(len(X), n_joints, n_dim, T).astype(np.float32)
    out = dict(X=X, subj=subj, test=test)
    if "_clf_" in task:
        classes, yi = np.unique(label_strings(y, task, rules), return_inverse=True)
        out.update(y=yi.astype(np.int64), classes=classes)
    else:
        out.update(y=np.asarray(y).astype(np.float32))
    info_out = dict(info)
    info_out.update(n_samples=int(len(X)), n_folds=len(folds), problems=problems)
    return (out, info_out, diag)


def write_task(out_dir, task, arrays, info_out):
    npz_path = os.path.join(out_dir, task + ".npz")
    json_path = os.path.join(out_dir, task + ".json")
    np.savez_compressed(npz_path, **arrays)
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(info_out, f, indent=1)
    return (npz_path, json_path)


def arrays_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return (
            False,
            "dtype/shape %s%s vs %s%s" % (a.dtype, a.shape, b.dtype, b.shape),
        )
    if md5_arr(a) != md5_arr(b):
        return (False, "bytes differ")
    return (True, "")


def verify_task(out_dir, frozen_dir, task, keys):
    p_new = os.path.join(out_dir, task + ".npz")
    p_fro = os.path.join(frozen_dir, task + ".npz")
    zn = np.load(p_new, allow_pickle=True)
    zf = np.load(p_fro, allow_pickle=True)
    bad = []
    for k in keys:
        if k not in zn.files or k not in zf.files:
            bad.append(
                "%s: key 缺失 new=%s frozen=%s" % (k, k in zn.files, k in zf.files)
            )
            continue
        ok, why = arrays_equal(zn[k], zf[k])
        if not ok:
            bad.append("%s: %s" % (k, why))
    jn = json.load(open(os.path.join(out_dir, task + ".json"), encoding="utf-8"))
    jf = json.load(open(os.path.join(frozen_dir, task + ".json"), encoding="utf-8"))
    json_equal = jn == jf
    json_byte = md5_file(os.path.join(out_dir, task + ".json")) == md5_file(
        os.path.join(frozen_dir, task + ".json")
    )
    file_byte = md5_file(p_new) == md5_file(p_fro)
    member_equal = npz_members(p_new) == npz_members(p_fro)
    return (
        bad,
        json_equal,
        {
            "json_byte_equal": json_byte,
            "npz_byte_equal": file_byte,
            "npz_member_equal": member_equal,
        },
    )


def npz_members(path):
    import zipfile

    with zipfile.ZipFile(path) as z:
        return {
            i.filename: hashlib.md5(z.read(i.filename)).hexdigest()
            for i in z.infolist()
        }


def arrays_fingerprint(data_dir, tasks):
    h = hashlib.sha256()
    for task in sorted(tasks):
        z = np.load(os.path.join(data_dir, task + ".npz"), allow_pickle=True)
        for k in sorted(z.files):
            a = z[k]
            h.update(("%s|%s|%s|%s|" % (task, k, a.dtype, a.shape)).encode("utf-8"))
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def file_fingerprint(data_dir, names):
    lines = ["%s  %s" % (md5_file(os.path.join(data_dir, n)), n) for n in sorted(names)]
    return hashlib.md5("\n".join(lines).encode("utf-8")).hexdigest()


def iter_tasks(raw_root, only=None):
    for split in ("classification", "regression"):
        d = os.path.join(raw_root, split)
        if not os.path.isdir(d):
            raise PreprocessError("缺目录: %s" % d)
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if os.path.isdir(p) and (only is None or only in name):
                yield (p, name)


def same_path(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prepare Rehab-Pile tasks")
    ap.add_argument(
        "--raw", required=True, help="原始 RehabPile 根（含 classification/regression）"
    )
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument(
        "--verify", help="冻结 npz 目录；逐数组对比并写 <out>.verification.json"
    )
    ap.add_argument("--rules", default=RULES, help="Task metadata and label formats")
    ap.add_argument(
        "--classes-format",
        choices=["historical", "strict"],
        default=None,
        help="historical=逐数组复现冻结件（默认）；strict=数值统一 float 语义",
    )
    ap.add_argument("--limit", type=int, help="只处理前 N 个任务")
    ap.add_argument("--tasks", help="只处理名字包含该子串的任务")
    ap.add_argument(
        "--force", action="store_true", help="输出目录非空时重建（覆盖本脚本产物）"
    )
    ap.add_argument("--dry-run", action="store_true", help="只清点，不写文件")
    args = ap.parse_args(argv)
    start_srv, t0 = (_srv_now(), time.time())
    rules = json.load(open(args.rules, "r", encoding="utf-8"))
    if args.classes_format:
        rules["classes_format"] = dict(rules["classes_format"])
        rules["classes_format"]["mode"] = args.classes_format
    raw = os.path.abspath(args.raw)
    out = os.path.abspath(args.out)
    if not os.path.isdir(raw):
        print("FATAL: --raw 不存在: %s" % raw, file=sys.stderr)
        return 2
    if same_path(out, raw) or out.startswith(raw + os.sep):
        print("FATAL: --out 不得位于原始数据目录内", file=sys.stderr)
        return 2
    if (
        os.path.isdir(out)
        and os.listdir(out)
        and (not args.force)
        and (not args.dry_run)
    ):
        print(
            "FATAL: --out 非空: %s（重跑用 --force；禁止覆盖冻结目录）" % out,
            file=sys.stderr,
        )
        return 2
    if args.verify:
        if same_path(out, args.verify):
            print("FATAL: --out 与 --verify 不能是同一目录", file=sys.stderr)
            return 2
    manifest = (
        json.load(open(MANIFEST, "r", encoding="utf-8"))
        if os.path.isfile(MANIFEST)
        else {}
    )
    frozen = manifest.get("data_dir")
    if frozen and same_path(out, frozen):
        print("FATAL: --out 指向冻结数据目录（拒绝写入）", file=sys.stderr)
        return 2
    if not args.dry_run:
        os.makedirs(out, exist_ok=True)
    tasks = list(iter_tasks(raw, args.tasks))
    if args.limit:
        tasks = tasks[: args.limit]
    print(
        "tasks=%d raw=%s out=%s verify=%s classes=%s"
        % (len(tasks), raw, out, args.verify or "-", rules["classes_format"]["mode"])
    )
    done, failures, diags = ([], [], {})
    for task_dir, task in tasks:
        try:
            arrays, info_out, task_diag = pack(
                task_dir, task, rules, rules["classes_format"]["mode"]
            )
            if task_diag:
                diags[task] = task_diag
            if not args.dry_run:
                npz_p, json_p = write_task(out, task, arrays, info_out)
                done.append(task)
                print(
                    "  [OK] %-22s N=%-5d K=%d keys=%s"
                    % (
                        task,
                        arrays["X"].shape[0],
                        arrays["test"].shape[0],
                        ",".join(arrays.keys()),
                    )
                )
        except PreprocessError as e:
            failures.append("%s: %s" % (task, e))
            print("  [FAIL] %s" % e, file=sys.stderr)
    if args.dry_run:
        print("dry-run: %d tasks 清点完成；未写文件" % len(tasks))
        return 0
    meta = {
        "schema_version": "PREPROC-1.0",
        "job_id": "preprocess",
        "batch_id": "v2",
        "run_kind": "preprocess",
        "argv": list(sys.argv),
        "code": {
            "path": "rehab/preprocess.py",
            "md5": md5_file(os.path.abspath(__file__)),
        },
        "rules": {"path": os.path.relpath(args.rules, XL), "md5": md5_file(args.rules)},
        "raw_root": raw,
        "out_root": out,
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "times": {
            "start_srv": start_srv,
            "end_srv": _srv_now(),
            "duration_s": round(time.time() - t0, 2),
        },
        "inputs": [{"path": raw, "n_tasks": len(tasks)}],
        "outputs": [],
        "diagnostics": diags,
        "problems_allowlist": rules.get("known_problems_expected", {}),
        "checks": {},
    }
    names = sorted(os.listdir(out)) if os.path.isdir(out) else []
    names = [n for n in names if n.endswith((".npz", ".json"))]
    for n in names:
        p = os.path.join(out, n)
        meta["outputs"].append(
            {"path": n, "md5": md5_file(p), "size": os.path.getsize(p)}
        )
    meta["files_fingerprint"] = file_fingerprint(out, names)
    meta["arrays_fingerprint"] = arrays_fingerprint(out, [t for _, t in tasks])
    rc = 0
    if args.verify:
        print("=== verify vs %s ===" % args.verify)
        bad = []
        json_ok = json_byte_ok = npz_byte_ok = member_ok = 0
        for _, task in tasks:
            keys = ["X", "subj", "test"] + (
                ["y", "classes"] if "_clf_" in task else ["y"]
            )
            tb, jeq, extra = verify_task(out, args.verify, task, keys)
            if tb:
                bad.append({"task": task, "diffs": tb})
            json_ok += 1 if jeq else 0
            json_byte_ok += 1 if extra["json_byte_equal"] else 0
            npz_byte_ok += 1 if extra["npz_byte_equal"] else 0
            member_ok += 1 if extra["npz_member_equal"] else 0
        if not bad and npz_byte_ok == len(tasks) and (json_byte_ok == len(tasks)):
            classification = "(a) 逐字节相同"
        elif not bad and member_ok == len(tasks) and (json_byte_ok == len(tasks)):
            classification = (
                "(b) 仅 ZIP 容器差异（成员/数组/json 全部相同；环境性，容器元数据不同）"
            )
        elif not bad:
            classification = "(b) 数组相同但成员/文件有差异（需检查编码）"
        else:
            classification = "array_mismatch"
        vnames = [
            n for n in sorted(os.listdir(args.verify)) if n.endswith((".npz", ".json"))
        ]
        report = {
            "schema_version": "DATA_REBUILD-1.0",
            "raw_root": raw,
            "out_root": out,
            "verify_dir": os.path.abspath(args.verify),
            "n_tasks": len(tasks),
            "arrays_equal_tasks": len(tasks) - len(bad),
            "mismatches": bad,
            "json_equal_tasks": json_ok,
            "json_byte_equal_tasks": json_byte_ok,
            "npz_byte_equal_tasks": npz_byte_ok,
            "npz_member_equal_tasks": member_ok,
            "classification": classification,
            "arrays_fingerprint_new": meta["arrays_fingerprint"],
            "arrays_fingerprint_frozen": arrays_fingerprint(
                args.verify, [t for _, t in tasks]
            ),
            "files_fingerprint_new": meta["files_fingerprint"],
            "files_fingerprint_frozen": file_fingerprint(args.verify, vnames),
            "verdict": "PASS" if not bad and (not failures) else "FAIL",
        }
        with open(out + ".verification.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        meta["checks"]["C18"] = {
            "verdict": report["verdict"],
            "arrays_equal_tasks": report["arrays_equal_tasks"],
            "n_tasks": report["n_tasks"],
            "report": "<out>.verification.json",
        }
        print(
            "verify: arrays_equal=%d/%d json_equal=%d/%d json_byte=%d npz_byte=%d member_equal=%d mismatches=%d"
            % (
                report["arrays_equal_tasks"],
                report["n_tasks"],
                json_ok,
                len(tasks),
                json_byte_ok,
                npz_byte_ok,
                member_ok,
                len(bad),
            )
        )
        print("C18 classification: %s" % classification)
        rc = 0 if report["verdict"] == "PASS" else 1
    if failures:
        meta["failures"] = failures
        rc = 1
    meta["times"]["rc"] = rc
    with open(out + ".meta.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(
        "done: %d tasks, failures=%d, files_fingerprint=%s, arrays_fingerprint=%s"
        % (
            len(done),
            len(failures),
            meta["files_fingerprint"][:16],
            meta["arrays_fingerprint"][:16],
        )
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
