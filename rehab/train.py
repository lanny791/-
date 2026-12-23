import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from collections import OrderedDict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import auc_bin, auc_multi, bal_acc, softmax

HERE = os.path.dirname(os.path.abspath(__file__))
XL = os.path.dirname(HERE)
MANIFEST = os.path.join(XL, "configs", "dataset.json")

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_FIX = 64
CHUNK = 256
DATA_FP_KEY = "data_total"


class TrainError(Exception):
    pass


def _srv_now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_arr(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def set_deterministic(seed, det=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if det:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def _argv_no_duplicates(argv):
    seen, dup = (set(), [])
    for a in argv:
        if a.startswith("--"):
            if a in seen:
                dup.append(a)
            seen.add(a)
    return dup


def load_manifest():
    if not os.path.isfile(MANIFEST):
        raise TrainError("Missing dataset manifest")
    with open(MANIFEST, "r", encoding="utf-8") as f:
        return json.load(f)


def skeleton(chains, J):
    und = {}
    for ch in chains:
        for a, b in zip(ch[:-1], ch[1:]):
            if a != b:
                und.setdefault(a, set()).add(b)
                und.setdefault(b, set()).add(a)
    root = chains[0][0]
    parent = {root: root}
    q = deque([root])
    while q:
        u = q.popleft()
        for v in sorted(und.get(u, ())):
            if v not in parent:
                parent[v] = u
                q.append(v)
    for j in range(J):
        parent.setdefault(j, root)
    edges = [(p, c) for c, p in parent.items() if c != p]
    return (edges, parent, root)


def adjacency(J, edges):
    A = np.zeros((3, J, J), np.float32)
    A[0] = np.eye(J)
    for p, c in edges:
        A[1, c, p] = 1
        A[2, p, c] = 1
    for k in (1, 2):
        d = A[k].sum(1, keepdims=True)
        d[d == 0] = 1
        A[k] = A[k] / d
    return torch.tensor(A)


def resample(X, T_out):
    N, J, D, T = X.shape
    x = torch.as_tensor(X).reshape(N, J * D, T)
    x = F.interpolate(x, size=T_out, mode="linear", align_corners=True)
    return x.reshape(N, J, D, T_out)


def lib_of(name):
    return name.split("_")[0]


class TaskInfo:
    def __init__(self, data_dir, name):
        self.name = name
        self.lib = lib_of(name)
        z = np.load(os.path.join(data_dir, name + ".npz"), allow_pickle=False)
        self.info = json.load(
            open(os.path.join(data_dir, name + ".json"), encoding="utf-8")
        )
        self.X = z["X"].astype(np.float32)
        self.test = z["test"]
        self.clf = "_clf_" in name
        y = z["y"].reshape(len(self.X))
        self.y = y.astype(np.int64) if self.clf else y.astype(np.float32)
        self.n_classes = int(self.y.max()) + 1 if self.clf else 1
        self.N, self.J, self.D, self.T = self.X.shape
        self.k = min(self.D, 3)
        self.edges, self.parent, self.root = skeleton(
            self.info["kinematic_tree"], self.J
        )
        self.score_range = (
            tuple(self.info["score_range"]) if self.info.get("score_range") else None
        )
        s = np.array([str(x).strip() for x in z["subj"]])
        if not (len(s) and all(len(x) and x.lower() not in ("nan", "none") for x in s)):
            s = np.array(["x"] * len(s), dtype=object)
            for k in range(len(self.test)):
                s[self.test[k]] = "fold%d" % k
        self.subj = s.astype(str)
        self.raw = resample(self.X, T_FIX).numpy()
        self.parent_idx = torch.tensor(
            [self.parent[j] for j in range(self.J)], dtype=torch.long
        )

    @property
    def n_folds(self):
        return len(self.test)


class Geo:
    def __init__(self, ti, Xtr):
        self.k, self.root = (ti.k, ti.root)
        P = Xtr[:, :, : ti.k]
        bl = [np.linalg.norm(P[:, c] - P[:, p], axis=1).mean() for p, c in ti.edges]
        self.scale = float(np.median([b for b in bl if b > 0]) or 1.0)

    def __call__(self, X):
        P = X[:, :, : self.k].copy()
        root = P[:, self.root : self.root + 1].copy()
        P = P - root
        P[:, self.root] = root[:, 0] - root[:, 0, :, :1]
        P = P / self.scale
        if self.k == 2:
            P = np.concatenate(
                [P, np.zeros((P.shape[0], P.shape[1], 1, P.shape[3]), np.float32)], 2
            )
        return P.astype(np.float32)


def relation_channels(P, parent_idx):
    par = parent_idx.to(P.device)
    out = [P, P - P[:, par]]
    out.append(P.pow(2).sum(2, keepdim=True).sqrt())
    d = P[:, :, None] - P[:, None, :]
    pd = d.pow(2).sum(3).add(1e-06).sqrt()
    out.append(pd.mean(2, keepdim=True))
    out.append(pd.max(2).values.unsqueeze(2))
    return torch.cat(out, 2)


def pt_channels(P, parent_idx):
    par = parent_idx.to(P.device)
    bone = P - P[:, par]
    vel = torch.zeros_like(P)
    vel[:, :, :, 1:] = (P[:, :, :, 1:] - P[:, :, :, :-1]) * P.shape[-1]
    speed = vel.pow(2).sum(2, keepdim=True).sqrt()
    return torch.cat([P, bone, vel, speed], 2)


def build_inputs(ti, geo, inp):
    X = geo(ti.raw)
    P = torch.from_numpy(X).to(DEV)
    fn = {"rel": relation_channels, "pt": pt_channels}.get(inp)
    if fn is not None:
        P = torch.cat(
            [fn(P[i : i + CHUNK], ti.parent_idx) for i in range(0, len(P), CHUNK)], 0
        )
    return P


def pct_rank(v):
    v = np.asarray(v, float)
    n = len(v)
    if n < 2 or np.allclose(v, v[0]):
        return np.zeros(n, np.float32)
    o = v.argsort(kind="mergesort")
    r = np.empty(n)
    r[o] = np.arange(n, dtype=float)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    s = np.zeros(len(cnt))
    np.add.at(s, inv, r)
    return ((s / cnt)[inv] / (n - 1)).astype(np.float32)


def augment(x, lo=0.85):
    B, J, C, T = x.shape
    L = max(8, int(round(T * float(np.random.uniform(lo, 1.0)))))
    s = int(np.random.randint(0, T - L + 1))
    y = F.interpolate(
        x[..., s : s + L].reshape(B, J * C, L),
        size=T,
        mode="linear",
        align_corners=True,
    ).reshape(B, J, C, T)
    sc = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
    return y * sc + 0.01 * torch.randn_like(y)


class JointEncoder(nn.Module):
    def __init__(self, cin, w=64, dz=64, drop=0.2):
        super().__init__()

        def norm(n):
            return nn.GroupNorm(max(1, n // 8), n)

        self.tconv = nn.Sequential(
            nn.Conv1d(cin, w, 5, padding=2),
            norm(w),
            nn.GELU(),
            nn.Conv1d(w, dz, 5, padding=2),
            norm(dz),
            nn.GELU(),
            nn.Conv1d(dz, dz, 3, padding=1),
            norm(dz),
            nn.GELU(),
        )
        self.jatt = nn.Sequential(nn.Linear(2 * dz, 32), nn.Tanh(), nn.Linear(32, 1))
        self.drop = nn.Dropout(drop)
        self.dz = dz

    def forward(self, x):
        B, J, C, T = x.shape
        h = self.tconv(x.reshape(B * J, C, T))
        h = torch.cat([h.mean(2), h.max(2).values], 1).reshape(B, J, 2 * self.dz)
        a = torch.softmax(self.jatt(h).squeeze(-1), 1)
        return self.drop((h * a.unsqueeze(-1)).sum(1))


class STBlock(nn.Module):
    def __init__(self, cin, cout, K=3, stride=1, drop=0.1, kt=9):
        super().__init__()
        self.K = K
        self.gcn = nn.Conv2d(cin, cout * K, 1)
        g = 8 if cout % 8 == 0 else 1
        self.tcn = nn.Sequential(
            nn.GroupNorm(g, cout),
            nn.ReLU(),
            nn.Conv2d(cout, cout, (kt, 1), (stride, 1), (kt // 2, 0)),
            nn.GroupNorm(g, cout),
            nn.Dropout(drop),
        )
        self.res = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(
                nn.Conv2d(cin, cout, 1, (stride, 1)), nn.GroupNorm(g, cout)
            )
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, A):
        y = self.gcn(x)
        B_, KC, T_, V_ = y.shape
        M = A + torch.eye(V_, device=A.device) * self.alpha
        y = torch.einsum("bkctv,kvw->bctw", y.view(B_, self.K, KC // self.K, T_, V_), M)
        return F.relu(self.tcn(y) + self.res(x))


class GraphEncoder(nn.Module):
    def __init__(self, cin, width=48, drop=0.1, K=3):
        super().__init__()
        ch = (32, width, width)
        self.blocks = nn.ModuleList(
            [
                STBlock(cin, ch[0], K, drop=drop),
                STBlock(ch[0], ch[1], K, stride=2, drop=drop),
                STBlock(ch[1], ch[2], K, drop=drop),
            ]
        )
        self.inp = nn.GroupNorm(1, cin)
        self.dz = ch[-1]

    def forward(self, x, A):
        h = self.inp(x.permute(0, 2, 3, 1))
        for b in self.blocks:
            h = b(h, A)
        return h.mean((2, 3))


class MotionNetwork(nn.Module):
    def __init__(
        self, n_out, cin=9, w=64, dz=64, drop=0.2, enc="set", n_dom=0, n_axis=0
    ):
        super().__init__()
        self.enc_kind = enc
        self.n_axis = n_axis
        if enc == "gcn":
            self.enc = GraphEncoder(cin, width=w, drop=drop)
            dim = self.enc.dz
        else:
            self.enc = JointEncoder(cin, w, dz, drop)
            dim = 2 * dz
        if n_axis:
            self.axb = nn.Sequential(
                nn.Linear(n_axis, 32), nn.GELU(), nn.Linear(32, 32)
            )
            dim += 32
        self.n_dom = n_dom
        self.dim = dim
        if n_dom:
            self.gamma = nn.Parameter(torch.ones(n_dom, 1))
            self.beta = nn.Parameter(torch.zeros(n_dom, 1))
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(0.3), nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, n)
                )
                for n in n_out
            ]
        )

    def forward(self, x, tid, A=None, did=None, ax=None):
        z = self.enc(x, A) if self.enc_kind in ("gcn",) else self.enc(x)
        if self.n_dom and did is not None:
            z = self.gamma[did] * z + self.beta[did]
        if self.n_axis and ax is not None:
            z = torch.cat([z, self.axb(ax)], 1)
        return self.heads[tid](z)


def split_fold(tinfo, k, train_frac=1.0, seed=0):
    import zlib

    tr, te = ({}, {})
    for name, ti in tinfo.items():
        test = ti.test[k].copy() if ti.n_folds > k else np.zeros(len(ti.y), bool)
        S = set(ti.subj[test].tolist())
        for o in tinfo.values():
            if o.lib == ti.lib and o.n_folds > k:
                S |= set(o.subj[o.test[k]].tolist())
        tr[name] = np.array([i for i in range(len(ti.y)) if ti.subj[i] not in S], int)
        te[name] = np.where(test)[0]
        if train_frac < 1.0 and len(tr[name]):
            subs = np.array(sorted(set(ti.subj[tr[name]].tolist())))
            crc = zlib.crc32(name.encode("utf-8")) % 100000
            rng = np.random.default_rng(
                (int(seed) * 100000 + int(k) * 1000 + crc) % 2**32
            )
            keep = set(
                subs[
                    rng.permutation(len(subs))[
                        : max(2, int(round(len(subs) * float(train_frac))))
                    ]
                ].tolist()
            )
            tr[name] = np.array([i for i in tr[name] if ti.subj[i] in keep], int)
    return (tr, te)


def perturb_input(xb, spec, seed=0):
    kind, _, lv = str(spec).partition(":")
    lv = float(lv) if lv else 0.0
    if lv <= 0:
        return xb
    g = torch.Generator().manual_seed(int(seed))
    n = xb.shape[0]
    if kind == "noise":
        sd = float(xb.std()) or 1.0
        return xb + lv * sd * torch.randn(xb.shape, generator=g).to(xb.device)
    if kind == "channels":
        keep = (
            (torch.rand(n, 1, xb.shape[2], 1, generator=g) >= lv).float().to(xb.device)
        )
        return xb * keep
    if kind == "frames":
        keep = (
            (torch.rand(n, 1, 1, xb.shape[3], generator=g) >= lv).float().to(xb.device)
        )
        return xb * keep
    raise TrainError("unknown --perturb kind: %s" % kind)


def eval_fold(ti, te_idx, out, tr_idx):
    y = ti.y[te_idx]
    d = {}
    if ti.clf:
        P = softmax(out.numpy())[:, : ti.n_classes]
        p = P.argmax(1)
        d["acc"] = float((p == y).mean())
        d["bal"] = bal_acc(y, p)
        if ti.n_classes == 2:
            d["auc"] = auc_bin(y, P[:, 1]) if len(set(y)) > 1 else float("nan")
        else:
            d["auc"] = auc_multi(y, P)
        ytr = ti.y[tr_idx]
        if len(ytr):
            vals, cnt = np.unique(ytr, return_counts=True)
            d["maj_acc"] = float((y == vals[cnt.argmax()]).mean())
    else:
        d["mae"] = float(
            np.abs(
                out.numpy().reshape(-1).astype(np.float64) - y.astype(np.float64)
            ).mean()
        )
    return d


def run_fold(
    tinfo, args, k, seed, fold_models_dir, model_factory=None, head_groups=None
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = split_fold(tinfo, k, args.train_frac, args.seed)
    X, rank, mean_sd = ({}, {}, {})
    for name, ti in tinfo.items():
        ref = tr[name] if len(tr[name]) > 3 else np.arange(len(ti.y))
        X[name] = build_inputs(ti, Geo(ti, ti.raw[ref]), args.inp)
        if args.znorm:
            r = torch.from_numpy(ref).to(DEV)
            sub = X[name][r]
            m = sub.mean(dim=(0, 2, 3), keepdim=True)
            s = sub.std(dim=(0, 2, 3), keepdim=True) + 1e-06
            X[name] = (X[name] - m) / s
        rank[name] = pct_rank(ti.y)
        mean_sd[name] = (float(np.mean(ti.y[ref])), float(np.std(ti.y[ref])) or 1.0)
    gidx, gnames = ({}, [])
    for n in tinfo:
        g = tinfo[n].name.rsplit("_", 1)[0]
        if g not in gidx:
            gidx[g] = len(gnames)
            gnames.append(g)
    if args.head == "task":
        n_out = [ti.n_classes if ti.clf else 1 for ti in tinfo.values()]
        hid = {n: i for i, n in enumerate(tinfo)}
    elif args.head == "group":
        n_out = []
        for g in gnames:
            ts = [tinfo[n] for n in tinfo if tinfo[n].name.rsplit("_", 1)[0] == g]
            n_out.append(max(t.n_classes for t in ts) if ts[0].clf else 1)
        groups = (
            head_groups
            if head_groups is not None
            else {n: tinfo[n].name.rsplit("_", 1)[0] for n in tinfo}
        )
        hid = {n: gidx[groups[n]] for n in tinfo}
    else:
        n_out = [1]
        hid = {n: 0 for n in tinfo}
    dom, ndom = ({}, 0)
    if args.film != "none":
        key = (
            (lambda n: tinfo[n].lib)
            if args.film == "lib"
            else lambda n: n.rsplit("_", 1)[0]
        )
        vals = sorted({key(n) for n in tinfo})
        dom = {n: vals.index(key(n)) for n in tinfo}
        ndom = len(vals)
    AX = {}
    if args.axes:
        from . import axes as axmod

        for name, ti in tinfo.items():
            ref = tr[name] if len(tr[name]) > 3 else np.arange(len(ti.y))
            a = axmod.axes_for_task(ti.raw[:, :, :3], ti.info["kinematic_tree"])
            A = np.column_stack(
                [
                    np.nan_to_num(a[k] if k in a else np.zeros(len(ti.y), np.float32))
                    for k in axmod.AXIS_KEYS
                ]
            ).astype(np.float32)
            mu = np.nanmean(A[ref], 0)
            sd = np.nanstd(A[ref], 0)
            sd = np.where(sd > 1e-06, sd, 1.0)
            AX[name] = torch.from_numpy(np.nan_to_num((A - mu) / sd)).to(DEV)
    cin = {"pos": 3, "rel": 9, "pt": 10}[args.inp]
    ax_dim = int(next(iter(AX.values())).shape[1]) if args.axes else 0
    model = (model_factory or MotionNetwork)(
        n_out,
        cin=cin,
        w=args.width,
        dz=args.width,
        drop=args.drop,
        enc=args.enc,
        n_dom=ndom,
        n_axis=ax_dim,
    ).to(DEV)
    A = {n: adjacency(ti.J, ti.edges).to(DEV) for n, ti in tinfo.items()}
    sw, yt = ({}, {})
    for name, ti in tinfo.items():
        if not ti.clf:
            continue
        y = ti.y[tr[name]].astype(np.int64)
        c = np.bincount(y, minlength=ti.n_classes).astype(float)
        w = c.sum() / (ti.n_classes * np.maximum(c, 1))
        sw[name] = torch.from_numpy(w[y].astype(np.float32)).to(DEV)
        yt[name] = torch.from_numpy(y).to(DEV)
    idx_tr = [i for i, n in enumerate(tinfo) if n in args.tr_names and len(tr[n]) >= 4]
    bs = args.batch
    steps = sum(int(np.ceil(len(tr[list(tinfo)[i]]) / bs)) for i in idx_tr)
    total = max(1, steps * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total, pct_start=0.1
    )
    for ep in range(args.epochs):
        model.train()
        for ti_i in rng.permutation(idx_tr):
            name = list(tinfo)[ti_i]
            ti = tinfo[name]
            idx = tr[name]
            perm = rng.permutation(len(idx))
            for s in range(0, len(perm), bs):
                b = idx[perm[s : s + bs]]
                if len(b) < 2:
                    continue
                xb = X[name][b]
                if not args.no_aug:
                    xb = augment(xb)
                out = model(
                    xb,
                    hid[name],
                    A[name],
                    dom.get(name, 0),
                    AX[name][b] if args.axes else None,
                )
                if args.head != "shared":
                    if ti.clf:
                        ls = F.cross_entropy(
                            out, yt[name][perm[s : s + bs]], reduction="none"
                        )
                        wb = sw[name][perm[s : s + bs]]
                        loss = (ls * wb).sum() / wb.sum().clamp_min(1e-06)
                    else:
                        yb = (ti.y[b] - mean_sd[name][0]) / mean_sd[name][1]
                        loss = F.huber_loss(
                            out.squeeze(1),
                            torch.from_numpy(yb.astype(np.float32)).to(DEV),
                        )
                else:
                    loss = F.huber_loss(
                        out.squeeze(1), torch.from_numpy(rank[name][b]).to(DEV)
                    )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
        if args.verbose:
            print("      ep %d/%d" % (ep + 1, args.epochs), flush=True)
    model.eval()
    res, preds = ({}, {})
    with torch.no_grad():
        for ti_i, (name, ti) in enumerate(tinfo.items()):
            if len(te[name]) < 2:
                continue
            xb = X[name][te[name]]
            if args.perturb and args.perturb.strip():
                xb = perturb_input(xb, args.perturb.strip(), args.seed * 1000 + ti_i)
            ab = AX[name][te[name]] if args.axes else None
            out = model(xb, hid[name], A[name], dom.get(name, 0), ab).cpu()
            extra = {"target_scale": "original"}
            if ti.clf:
                res[name] = eval_fold(ti, te[name], out, tr[name])
            else:
                tr_idx = tr[name]
                extra["mu"] = float(np.mean(ti.y[tr_idx].astype(np.float64)))
                extra["sigma"] = float(np.std(ti.y[tr_idx].astype(np.float64), ddof=0))
                out = out * float(extra["sigma"]) + float(extra["mu"])
                if ti.score_range:
                    lo, hi = (float(ti.score_range[0]), float(ti.score_range[1]))
                    out = torch.clamp(out, lo, hi)
                res[name] = eval_fold(ti, te[name], out, tr[name])
            preds[name] = dict(
                idx=te[name].astype(np.int32),
                out=out.numpy().astype(np.float32),
                **extra,
            )
            if fold_models_dir:
                torch.save(
                    model.state_dict(), os.path.join(fold_models_dir, "%s.pt" % name)
                )
    return (res, preds)


def data_and_fold_fingerprints(data_dir, names):
    files = sorted(
        os.path.join(data_dir, n)
        for n in os.listdir(data_dir)
        if n.endswith((".npz", ".json"))
    )
    lines = ["%s  %s" % (md5_file(p), os.path.basename(p)) for p in files]
    data_fp = hashlib.md5("\n".join(lines).encode()).hexdigest()
    folds = []
    for n in sorted(x for x in os.listdir(data_dir) if x.endswith(".npz")):
        z = np.load(os.path.join(data_dir, n), allow_pickle=False)
        folds.append("%s:%s" % (n[:-4], md5_arr(z["test"])))
    fold_fp = hashlib.md5("\n".join(folds).encode()).hexdigest()
    return (data_fp, fold_fp)


def build_meta(
    args,
    job_dir,
    t0,
    rc,
    data_fp,
    fold_fp,
    eval_folds,
    n_tasks,
    start_srv=None,
    evaluated_cells=0,
):
    from pathlib import Path

    source = (
        Path(__file__).with_name("lodo.py")
        if getattr(args, "mode", "") == "lodo"
        else Path(__file__)
    )
    manifest = load_manifest()
    return dict(
        job_id=args.job_id,
        run_kind=getattr(args, "mode", "train"),
        code={
            "path": source.name,
            "md5": md5_file(source),
            "files": {
                p.relative_to(HERE).as_posix(): md5_file(p)
                for p in sorted(Path(HERE).rglob("*.py"))
            },
        },
        data=dict(data_fingerprint=data_fp, n_tasks=n_tasks),
        folds=dict(
            fold_fingerprint=fold_fp,
            evaluated_folds=eval_folds,
            evaluated_cells=evaluated_cells,
        ),
        config=dict(
            effective_config=vars(args), seed=args.seed, deterministic=not args.no_det
        ),
        env=dict(
            torch=str(torch.__version__),
            numpy=np.__version__,
            cuda=torch.version.cuda,
            python=platform.python_version(),
        ),
        times=dict(start=start_srv, end=_srv_now(), duration_s=time.time() - t0, rc=rc),
        outputs=[
            dict(path=f.name, md5=md5_file(f), size=f.stat().st_size)
            for f in sorted(Path(job_dir).iterdir())
            if f.is_file() and f.name != "run.meta.json"
        ],
        checks=dict(
            data_matches=data_fp == manifest["data_total"],
            folds_match=fold_fp == manifest["folds_total"],
        ),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a shared skeleton encoder")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="批次根（如 outputs/main）")
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--enc", choices=["gcn", "set"], default="gcn")
    ap.add_argument("--inp", choices=["pt", "rel"], default="pt")
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head", choices=["group", "task", "shared"], default="group")
    ap.add_argument("--film", choices=["group", "lib", "none"], default="group")
    ap.add_argument("--znorm", action="store_true")
    ap.add_argument("--axes", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--perturb", default="", help="noise:0.05|channels:0.2|frames:0.4")
    ap.add_argument("--fold", type=int, default=None, help="只跑某折")
    ap.add_argument("--folds-list", default=None, help="逗号分隔的折号")
    ap.add_argument("--tasks", type=int, default=None, help="只跑前 N 个任务")
    ap.add_argument("--task-names", default=None, help="逗号分隔任务名")
    ap.add_argument(
        "--smoke", action="store_true", help="Two epochs on two tasks in one fold"
    )
    ap.add_argument(
        "--no-det", action="store_true", help="Allow nondeterministic kernels"
    )
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.tasks = args.tasks or 2
        args.epochs = 2
        args.fold = 0 if args.fold is None else args.fold

    t0 = time.time()
    t0_srv = _srv_now()
    try:
        set_deterministic(args.seed, det=not args.no_det)
        names = sorted(f[:-4] for f in os.listdir(args.data) if f.endswith(".npz"))
        if args.task_names:
            want = {x.strip() for x in args.task_names.split(",") if x.strip()}
            names = [n for n in names if n in want]
        elif args.tasks:
            names = names[: args.tasks]
        if not names:
            raise TrainError("数据目录无 npz: %s" % args.data)
        tinfo = OrderedDict((n, TaskInfo(args.data, n)) for n in names)
        args.tr_names = list(tinfo)
        data_fp, fold_fp = data_and_fold_fingerprints(args.data, names)
        job_dir = os.path.join(args.out, args.job_id)
        os.makedirs(job_dir, exist_ok=False)
        if args.folds_list:
            folds = [int(x) for x in args.folds_list.split(",") if x.strip() != ""]
        else:
            folds = (
                [args.fold]
                if args.fold is not None
                else list(range(max(t.n_folds for t in tinfo.values())))
            )
        all_res, preds = ([], {})
        for k in folds:
            res, pr = run_fold(tinfo, args, k, args.seed, None)
            all_res.append(res)
            for name, d in pr.items():
                preds["%s__f%d__idx" % (name, k)] = d["idx"]
                preds["%s__f%d__out" % (name, k)] = d["out"]
                if "target_scale" in d:
                    preds["%s__f%d__target_scale" % (name, k)] = np.asarray(
                        d["target_scale"]
                    )
                for mk in ("mu", "sigma"):
                    if mk in d:
                        preds["%s__f%d__%s" % (name, k, mk)] = np.asarray(
                            d[mk], np.float64
                        )
            print("  fold %d: %d tasks evaluated" % (k, len(res)), flush=True)
        np.savez_compressed(os.path.join(job_dir, "preds.npz"), **preds)
        with open(
            os.path.join(job_dir, "metrics.json"), "w", encoding="utf-8", newline="\n"
        ) as f:
            json.dump(
                {
                    "folds": all_res,
                    "target_scale": {
                        "regression": "original",
                        "note": "original=__out 已回原尺度；μ/σ 记录在 preds npz 每折键",
                    },
                },
                f,
                ensure_ascii=False,
                indent=1,
            )
        evaluated_cells = sum(len(r) for r in all_res)
        meta = build_meta(
            args,
            job_dir,
            t0,
            0,
            data_fp,
            fold_fp,
            len(folds),
            len(tinfo),
            start_srv=t0_srv,
            evaluated_cells=evaluated_cells,
        )
        with open(
            os.path.join(job_dir, "run.meta.json"), "w", encoding="utf-8", newline="\n"
        ) as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(
            "saved %s (folds=%d, tasks=%d, det=%s)"
            % (job_dir, len(folds), len(tinfo), not args.no_det)
        )
        return 0
    except TrainError as e:
        sys.stderr.write("ERROR: %s\n" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
