import os
import sys

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import argparse
import contextlib
import datetime
import importlib.metadata
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .experiments import p0, p1, p2, source_rules
from .protocol import (
    HERE,
    HOLD,
    OUTPUT,
    atomic,
    digest,
    job_cells,
    key,
    load_tasks,
    plan,
    read,
    require,
    validate,
    verify_inputs,
)

OUT = OUTPUT / "supplement"
STATE = OUT / "manifest.json"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def environment():
    return dict(
        python=platform.python_version(),
        versions={
            pkg: importlib.metadata.version(pkg)
            for pkg in ("torch", "numpy", "scikit-learn", "scipy")
        },
    )


def stamp(tasks):
    return dict(
        inputs=verify_inputs(tasks),
        runtime=environment(),
        jobs=plan(tasks),
        sources={h: source_rules(tasks, h) for h in HOLD},
    )


@contextlib.contextmanager
def lock(path, wait=False):
    import fcntl

    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield None
            return
        yield f


def paths(j):
    d = OUT / "jobs" / j["id"]
    return (d, d / "predictions.npz", d / "complete.json")


def verify_job(tasks, j, runhash):
    d, p, m = paths(j)
    require(
        not d.is_symlink() and (not p.is_symlink()) and (not m.is_symlink()),
        "symlink in outputs",
    )
    rec = read(m)
    require(
        rec["run"] == runhash and rec["job"] == j and (digest(p) == rec["sha256"]),
        j["id"] + " receipt",
    )
    with np.load(p, allow_pickle=False) as z:
        validate(tasks, job_cells(tasks, j), z, j["stage"], True, j.get("split", "lib"))
    detail = rec["detail"]
    if j["stage"] == "P2":
        rules = source_rules(tasks, j["lib"])
        signs = {
            n: v["sign"] if j["mode"] == "aligned" else 1 for n, v in rules.items()
        }
        require(
            detail["rules"] == rules
            and detail["applied"] == signs
            and (detail["normalization"] == "unlabelled target set"),
            j["id"] + " P2 protocol",
        )
    if j["stage"] == "P0":
        expected = {t for t, a in tasks.items() if j["lib"] in (a.lib, "all")}
        require(set(detail["exposure"]) == expected, "P0 training pool")
        for t in expected:
            a = tasks[t]
            k = j["fold"]
            if k < len(a.test):
                require(
                    detail["exposure"][t]["rows"] == key(a.train[k].tolist()),
                    "P0 training ID hash",
                )
    return rec


def completed(tasks, j, rh):
    try:
        verify_job(tasks, j, rh)
        return True
    except Exception as e:
        if paths(j)[2].exists():
            print("INVALID", j["id"], str(e), flush=True)
        return False


def commit(tasks, j, rh, threads, device):
    d, p, m = paths(j)
    require(not d.is_symlink(), "job directory link")
    d.mkdir(exist_ok=True)
    for old in (m, p):
        if old.exists():
            os.replace(old, d / (old.name + ".invalid-" + str(time.time_ns())))
    start = now()
    clock = time.monotonic()
    if j["stage"] == "P1":
        arr, detail = p1(tasks, j, threads)
    else:
        arr, detail = (p0 if j["stage"] == "P0" else p2)(tasks, j)
    validate(tasks, job_cells(tasks, j), arr, j["stage"], True, j.get("split", "lib"))
    with tempfile.NamedTemporaryFile(dir=d, suffix=".partial", delete=False) as tmp:
        np.savez_compressed(tmp, **arr)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, p)
    rec = dict(
        run=rh,
        job=j,
        sha256=digest(p),
        detail=detail,
        device=device,
        host=platform.node(),
        start=start,
        end=now(),
        elapsed=round(time.monotonic() - clock, 3),
    )
    atomic(m, rec)
    verify_job(tasks, j, rh)
    print(now(), "DONE", j["id"], rec["elapsed"], "s", flush=True)


def worker(args):
    require(os.environ.get("SUPP_RUN") and STATE.is_file(), "use run, not _worker")
    state = read(STATE)
    rh = key(state)
    require(
        rh == os.environ["SUPP_RUN"] and state["runtime"] == environment(),
        "worker provenance",
    )
    tasks = load_tasks()
    cpu = args.lane == "cpu"
    device = {"visible": os.environ["CUDA_VISIBLE_DEVICES"]}
    if not cpu:
        import torch

        require(
            torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "expected one isolated CUDA device",
        )
        device.update(
            name=torch.cuda.get_device_name(0),
            cuda=torch.version.cuda,
            torch=str(torch.__version__),
            memory=torch.cuda.get_device_properties(0).total_memory,
        )
    jobs = [j for j in state["jobs"] if (j["stage"] == "P1") == cpu]

    def weight(j):
        if j["stage"] != "P0":
            return 0
        return (
            sum(len(a.y) for a in tasks.values() if j["lib"] in (a.lib, "all"))
            * j["config"]["epochs"]
        )

    jobs.sort(key=lambda j: (j.get("rep", 0), -weight(j)))
    for j in jobs:
        if (OUT / "STOP").exists():
            print("Graceful stop requested", flush=True)
            return
        with lock(OUT / "locks" / (j["id"] + ".lock")) as lease:
            if lease is None or completed(tasks, j, rh):
                continue
            print(now(), "START", j["id"], device, flush=True)
            commit(tasks, j, rh, args.threads, device)
            if not cpu:
                torch.cuda.empty_cache()


def gpu_check(gpus):
    code = "import torch\nif not torch.cuda.is_available() or torch.cuda.device_count()!=NUM_GPU:\n    raise RuntimeError('Unexpected CUDA device count')\nprint('torch',torch.__version__,'CUDA',torch.version.cuda)\nfor i in range(NUM_GPU):\n    print(i,torch.cuda.get_device_name(i),torch.cuda.get_device_properties(i).total_memory)\n"
    subprocess.run(
        [sys.executable, "-B", "-c", code.replace("NUM_GPU", str(len(gpus)))],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus)),
    )


def launch(args, gpus, rh, lease, pending):
    procs = []
    lanes = []
    if any(j["stage"] != "P1" for j in pending):
        lanes += gpus
    if any(j["stage"] == "P1" for j in pending):
        lanes.append("cpu")
    try:
        for lane in lanes:
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="" if lane == "cpu" else lane,
                PYTHONHASHSEED="0",
                PYTHONDONTWRITEBYTECODE="1",
                SUPP_RUN=rh,
            )
            with (OUT / "logs" / ("lane-" + lane + ".log")).open("ab") as log:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "rehab.supplement.run",
                        "_worker",
                        "--lane",
                        lane,
                        "--threads",
                        str(args.threads),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    pass_fds=(lease.fileno(),),
                )
                procs.append(proc)
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                raise RuntimeError("worker failed, inspect logs before resuming")
            time.sleep(2)
        require(all(p.returncode == 0 for p in procs), "worker failed, see logs")
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def summary(tasks, state):
    from collections import Counter

    print("Jobs", dict(Counter(j["stage"] for j in state["jobs"])), state["runtime"])
    for h, rules in state["sources"].items():
        flipped = [n for n, v in rules.items() if v["sign"] < 0]
        omitted = [t for t, a in tasks.items() if a.lib != h and t not in rules]
        print(
            "P2",
            h,
            "sources",
            len(rules),
            "flips",
            len(flipped),
            "excluded",
            len(omitted),
        )
        if not flipped:
            print("NO CHANGE: negative control only", h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "status", "audit", "_worker"])
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lane", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    require(
        sys.platform.startswith("linux") and sys.version_info >= (3, 11),
        "Linux Python 3.11+ required",
    )
    require(args.threads >= 1, "positive CPU thread count required")
    if args.cmd == "_worker":
        return worker(args)
    tasks = load_tasks()
    if args.cmd == "status":
        require(STATE.is_file(), "no run yet")
        state = read(STATE)
        rh = key(state)
        for phase in ("P0", "P1", "P2"):
            rows = [j for j in state["jobs"] if j["stage"] == phase]
            print(phase, sum(completed(tasks, j, rh) for j in rows), "/", len(rows))
        print("Status checks stored receipts. Use audit for full provenance.")
        return
    from .report import baseline, publish

    state = stamp(tasks)
    rh = key(state)
    summary(tasks, state)
    baseline(tasks)
    print("Frozen references verified", rh, flush=True)
    gpus = [v.strip() for v in args.gpus.split(",")]
    if args.cmd in ("check", "run"):
        require(
            len(set(gpus)) == len(gpus) >= 1 and all(x.isdecimal() for x in gpus),
            "--gpus 0,1",
        )
        gpu_check(gpus)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sklearn.ensemble,torch;from rehab import train,et",
            ],
            cwd=HERE.parents[1],
            check=True,
        )
    if args.cmd == "check":
        return
    require(not OUTPUT.is_symlink() and (not OUT.is_symlink()), "output link forbidden")
    if args.cmd == "audit":
        require(STATE.is_file(), "nothing to audit")
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ("logs", "jobs", "locks", "reports"):
        require(not (OUT / part).is_symlink(), "unsafe output link")
        (OUT / part).mkdir(exist_ok=True)
    with lock(OUT / "controller.lock") as lease:
        require(lease is not None, "another controller or worker is active")
        if STATE.exists():
            require(
                key(read(STATE)) == rh,
                "code, environment or input changed, do not mix runs",
            )
        else:
            require(
                not any((OUT / "jobs").iterdir()), "missing manifest on nonempty run"
            )
            atomic(STATE, state)
        jobs = state["jobs"]
        if args.cmd == "run":
            require(not (OUT / "STOP").exists(), "STOP present, rename it to resume")
            pending = [j for j in jobs if not completed(tasks, j, rh)]
            print(len(pending), "jobs pending. Logs at", OUT / "logs", flush=True)
            if pending:
                require(shutil.disk_usage(OUT).free > 2 * 1024**3, "reserve 2 GiB")
                atomic(OUT / "latest.json", dict(status="pending", run=rh))
                launch(args, gpus, rh, lease, pending)
                if (OUT / "STOP").exists():
                    print("Stopped between jobs. No final audit published.")
                    return
        require(key(stamp(tasks)) == rh, "input change during run")
        require(
            {d.name for d in (OUT / "jobs").iterdir()} == {j["id"] for j in jobs},
            "job inventory",
        )
        receipts = {j["id"]: verify_job(tasks, j, rh) for j in jobs}
        report = publish(tasks, OUT, state, rh, receipts)
        atomic(
            OUT / "latest.json",
            dict(
                status="verified",
                run=rh,
                report=report.name,
                audit_sha256=digest(report / "audit.json"),
            ),
        )
        print("VERIFIED", report)


if __name__ == "__main__":
    main()
