import os
import platform
import tempfile
import time
from pathlib import Path

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import numpy as np
import torch
from torch import nn

from .. import train
from ..supplement import experiments as e
from ..supplement import protocol as p
from ..supplement import report as r
from ..supplement.protocol import (
    OUTPUT,
    atomic,
    cells,
    digest,
    key,
    prefix,
    read,
    require,
)

OUT = OUTPUT / "gates"
ARMS = ("B_fixed", "C_gate", "D_shared", "J0", "J1")
BASE = train.MotionNetwork


def adapter(d, w):
    return nn.Sequential(
        nn.Linear(d, w, bias=False), nn.GELU(), nn.Linear(w, d, bias=False)
    )


def network(arm, groups, seen):
    lib_ids = [p.LIBS.index(g.split("_")[0]) for g in groups]

    class GatedMotionNetwork(BASE):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            d = self.dim
            require(
                self.n_dom == len(groups) == 12
                and d == 48
                and (self.enc_kind == "gcn")
                and (not self.n_axis),
                "M1 architecture",
            )
            original = sum(x.numel() for x in self.parameters())
            with torch.random.fork_rng(devices=[]):
                require(arm in ARMS, "arm")
                if arm == "D_shared":
                    self.shared = adapter(d, 78)
                else:
                    self.private = nn.ModuleList(adapter(d, 6) for _ in p.LIBS)
                    if arm != "B_fixed":
                        self.gate = nn.Linear(d, d, bias=False)
                        self.offset = nn.Parameter(torch.zeros(len(groups), d))
                        nn.init.zeros_(self.gate.weight)
            self.original = original
            self.total = sum(x.numel() for x in self.parameters())
            require(
                self.total - original == (4608 if arm == "B_fixed" else 7488),
                "parameter count",
            )
            self.trace = []
            seen.append(self)

        def forward(self, x, tid, A=None, did=None, ax=None):
            if arm in ("B_fixed", "C_gate", "D_shared"):
                z = self.gamma[did] * self.enc(x, A) + self.beta[did]
                if arm == "D_shared":
                    h = z + 0.5 * self.shared(z)
                else:
                    delta = self.private[lib_ids[did]](z)
                    g = (
                        torch.sigmoid(self.gate(z) + self.offset[did])
                        if arm == "C_gate"
                        else 0.5
                    )
                    h = z + g * delta
                    if not self.training and arm == "C_gate":
                        self.trace.append(
                            (groups[did], g.detach().cpu().numpy(), None, None)
                        )
                return self.heads[tid](h)
            h = self.enc.inp(x.permute(0, 2, 3, 1))
            for block in self.enc.blocks:
                h = block(h, A)
            z = h.mean(dim=2).transpose(1, 2)
            z = self.gamma[did] * z + self.beta[did]
            delta = self.private[lib_ids[did]](z)
            context = z.mean(dim=1, keepdim=True) if arm == "J0" else z
            g = torch.sigmoid(self.gate(context) + self.offset[did])
            if not self.training:
                pooled = (z + g.mean(1, keepdim=True) * delta).mean(1)
                aux = self.heads[tid](pooled).detach().cpu().numpy()
                self.trace.append(
                    (groups[did], g.detach().cpu().numpy(), aux, z.shape[1])
                )
            return self.heads[tid]((z + g * delta).mean(1))

    return GatedMotionNetwork


def setup():
    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "one visible GPU expected",
    )
    t = p.load_tasks()
    stamp = p.verify_inputs(t)
    cfg = p.config(1, 0)
    ref = p.REF / "E1-m1" / "per_task_final.json"
    require(
        cfg["enc"] == "gcn"
        and cfg["width"] == 48
        and (cfg["epochs"] == 120)
        and (cfg["seed"] == 0),
        "M1 config",
    )
    orig = r.fetch(p.archived("E1-m1")[0], cells(t), t, "P0")
    truth = read(ref)["tasks"]
    for (n, k), x in orig.items():
        for f, v in r.metric(t[n], k, neural=x).items():
            if f != "ba_excl_single":
                r.confirm(v, truth[n]["folds"][k][f], (n, k, f))
    tables = sorted(set(map(p.group, t)))
    manifest = dict(
        stamp=stamp,
        script=digest(Path(__file__)),
        baseline=digest(ref),
        config=cfg,
        groups=tables,
        arms=list(ARMS),
        folds=8,
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        outcome="39 equal task means: accuracy, BA and AUC. MAE per database. C compared with B, D and A; J1 compared with J0 and averaged gates.",
    )
    return (t, manifest)


def fit(t, m, arm, k, test_epochs=None):
    cfg = m["config"].copy()
    if test_epochs is not None:
        cfg["epochs"] = test_epochs
    job = dict(config=cfg, fold=k, stage="P0", lib="all")
    seen = []
    z, info = e.p0(t, job, model_factory=network(arm, m["groups"], seen))
    expected = cells(t, fold=k)
    p.validate(t, expected, z, "P0", True)
    (model,) = seen
    if arm in ("B_fixed", "D_shared"):
        info.update(total=model.total, original=model.original)
        return (z, model, info)
    require(len(model.trace) == len(expected), "missing gates")
    require(model.gate.weight.abs().max().item() > 0, "no gate update")
    model.aux = {}
    for (g, w, aux, joints), (n, f) in zip(model.trace, expected):
        b = prefix(n, k)
        if arm == "C_gate":
            require(
                g == p.group(n)
                and w.shape == (len(z[b + "idx"]), 48)
                and np.isfinite(w).all()
                and (w.min() >= 0)
                and (w.max() <= 1),
                "gate alignment",
            )
            continue
        require(
            g == p.group(n)
            and joints == e.neural_data(tuple(t))[n].J
            and (w.shape == (int(t[n].test[f].sum()), 1 if arm == "J0" else joints, 48))
            and np.isfinite(w).all()
            and (w.min() >= 0)
            and (w.max() <= 1),
            "gate alignment",
        )
        if t[n].c == 1:
            aux = aux * float(z[b + "sigma"]) + float(z[b + "mu"])
            if t[n].limits:
                aux = np.clip(aux, *t[n].limits)
        require(
            aux.shape == z[b + "out"].shape and np.isfinite(aux).all(), "intervention"
        )
        if arm == "J0":
            require(
                np.allclose(aux, z[b + "out"], atol=1e-05, rtol=1e-06), "J0 control"
            )
        model.aux[n] = aux
    info.update(total=model.total, original=model.original)
    return (z, model, info)


def verify(t, m, arm, k, d):
    rec = read(d / "complete.json")
    require(
        rec["run"] == key(m) and rec["arm"] == arm and (rec["fold"] == k), "wrong run"
    )
    files = {"predictions.npz", "weights.pt"}
    if arm in ("J0", "J1", "C_gate"):
        files.add("gates.npz")
    if arm in ("J0", "J1"):
        files.add("mean_gate.npz")
    require(
        set(rec["files"]) == files
        and all((digest(d / f) == v for f, v in rec["files"].items())),
        "checksum",
    )
    with np.load(d / "predictions.npz", allow_pickle=False) as z:
        p.validate(t, cells(t, fold=k), z, "P0", True)
    return rec


def execute(t, m, arms):
    require(key(read(OUT / "manifest.json")) == key(m), "run changed")
    jobs = OUT / "jobs"
    jobs.mkdir(exist_ok=True)
    print("RUN", key(m), flush=True)
    for k in range(8):
        exposure = None
        for arm in arms:
            if (OUT / "STOP").exists():
                return
            name = arm + "-f" + str(k)
            location = jobs / name
            if not location.exists():
                print("START", name, time.time(), flush=True)
                start = time.time()
                z, model, info = fit(t, m, arm, k)
                tmp = Path(tempfile.mkdtemp(prefix=".pending-", dir=jobs))
                np.savez_compressed(tmp / "predictions.npz", **z)
                torch.save(model.state_dict(), tmp / "weights.pt")
                if model.trace:
                    np.savez_compressed(
                        tmp / "gates.npz",
                        **{
                            n: w
                            for (n, f), (g, w, aux, j) in zip(
                                cells(t, fold=k), model.trace
                            )
                        },
                    )
                if arm in ("J0", "J1"):
                    np.savez_compressed(tmp / "mean_gate.npz", **model.aux)
                rec = dict(
                    run=key(m),
                    arm=arm,
                    fold=k,
                    info=info,
                    elapsed=time.time() - start,
                    files={f.name: digest(f) for f in tmp.iterdir()},
                )
                atomic(tmp / "complete.json", rec)
                verify(t, m, arm, k, tmp)
                os.rename(tmp, location)
                print("DONE", name, round(rec["elapsed"], 1), flush=True)
                del z, model
            data = verify(t, m, arm, k, location)["info"]["exposure"]
            require(exposure is None or data == exposure, "training exposure mismatch")
            exposure = data
    require(key(setup()[1]) == key(m), "fingerprint drift")
    print("LANE_COMPLETE", arms, key(m), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["init", "all", *ARMS])
    mode = parser.parse_args().mode
    require(mode in ("init", "all", *ARMS), "mode")
    import fcntl

    handles = []
    for arm in ARMS if mode in ("all", "init") else [mode]:
        lock = (OUT / (arm + ".lock")).open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handles.append(lock)
    t, m = setup()
    if mode in ("init", "all"):
        if not (OUT / "manifest.json").exists():
            atomic(OUT / "manifest.json", m)
        require(key(read(OUT / "manifest.json")) == key(m), "manifest")
        print("INIT", key(m))
    if mode != "init":
        execute(t, m, ARMS if mode == "all" else [mode])
