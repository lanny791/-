import numpy as np


def build_edges(kin_tree):
    e = set()
    for chain in kin_tree:
        for u, v in zip(chain[:-1], chain[1:]):
            if u != v:
                e.add((u, v) if u < v else (v, u))
    return sorted(e)


def build_angles(kin_tree):
    adj = {}
    for chain in kin_tree:
        for u, v in zip(chain[:-1], chain[1:]):
            if u == v:
                continue
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    triples = []
    for u, nbrs in adj.items():
        nb = sorted(nbrs)
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                triples.append((nb[i], u, nb[j]))
    return triples


def sparc(velocity, fs, padlevel=4, fc=10.0, amp_th=0.05):
    v = np.asarray(velocity, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 4 or np.allclose(v, 0):
        return np.nan
    N = len(v)
    Nfft = int(2 ** (np.ceil(np.log2(N)) + padlevel))
    f = np.arange(Nfft) * fs / (Nfft - 1)
    Mf = np.abs(np.fft.fft(v, Nfft))
    mx = Mf.max()
    if mx <= 0:
        return np.nan
    Mf = Mf / mx
    m = f <= fc
    f_sel, Mf_sel = (f[m], Mf[m])
    above = np.nonzero(Mf_sel >= amp_th)[0]
    if len(above) < 2:
        return np.nan
    sl = slice(above[0], above[-1] + 1)
    f_sel, Mf_sel = (f_sel[sl], Mf_sel[sl])
    if f_sel[-1] <= f_sel[0]:
        return np.nan
    df = np.diff(f_sel) / (f_sel[-1] - f_sel[0])
    return float(-np.sum(np.sqrt(df**2 + np.diff(Mf_sel) ** 2)))


AXIS_KEYS = [
    "C1_rom_mean",
    "C1_rom_max",
    "C2_ch_rom_mean",
    "C2_ch_rom_max",
    "A1_rom_mean",
    "A1_rom_max",
    "A2_comp_ratio",
    "A3_sparc",
    "A3_jerk",
    "A4_dur_frac",
    "A4_dur_frames",
]


def axes_for_task(X, kin_tree, fs=30.0):
    n, J, D, T = X.shape
    edges = build_edges(kin_tree)
    if edges:
        idx = np.array(edges)
        d = np.linalg.norm(X[:, idx[:, 0], :, :] - X[:, idx[:, 1], :, :], axis=2)
        bl = np.nanmedian(d, axis=(1, 2))
        bl = np.where(np.isfinite(bl) & (bl > 1e-06), bl, 1.0)
        X = X / bl[:, None, None, None]
    triples = [t for t in build_angles(kin_tree) if max(t) < J]
    out = {}
    root = X[:, 0, :, :]
    rel = X - root[:, None, :, :]
    dist = np.linalg.norm(rel, axis=2)
    d_rng = np.nanmax(dist, axis=2) - np.nanmin(dist, axis=2)
    out["C1_rom_mean"] = np.nanmean(d_rng, axis=1)
    out["C1_rom_max"] = np.nanmax(d_rng, axis=1)
    ch_rng = np.nanmax(X, axis=3) - np.nanmin(X, axis=3)
    out["C2_ch_rom_mean"] = np.nanmean(ch_rng, axis=(1, 2))
    out["C2_ch_rom_max"] = np.nanmax(ch_rng, axis=(1, 2))
    if not triples:
        for k in (
            "A1_rom_mean",
            "A1_rom_max",
            "A2_comp_ratio",
            "A3_sparc",
            "A3_jerk",
            "A4_dur_frac",
            "A4_dur_frames",
        ):
            out[k] = np.full(n, np.nan)
        return out
    K = len(triples)
    ang = np.full((n, K, T), np.nan, dtype=np.float32)
    for i in range(n):
        P = X[i]
        for k, (a, u, b) in enumerate(triples):
            v1 = P[a] - P[u]
            v2 = P[b] - P[u]
            den = np.linalg.norm(v1, axis=0) * np.linalg.norm(v2, axis=0)
            ok = den > 1e-08
            cos = np.full(T, np.nan)
            cos[ok] = np.sum(v1[:, ok] * v2[:, ok], axis=0) / den[ok]
            ang[i, k] = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    rng = np.nanmax(ang, axis=2) - np.nanmin(ang, axis=2)
    out["A1_rom_mean"] = np.nanmean(rng, axis=1)
    out["A1_rom_max"] = np.nanmax(rng, axis=1)
    primary = np.nanargmax(rng, axis=1)
    rng_primary = rng[np.arange(n), primary]
    mask = np.ones_like(rng, dtype=bool)
    mask[np.arange(n), primary] = False
    out["A2_comp_ratio"] = np.nansum(np.where(mask, rng, 0.0), axis=1) / (
        rng_primary + 1e-06
    )
    sp = np.full(n, np.nan)
    jk = np.full(n, np.nan)
    dur = np.full(n, np.nan)
    for i in range(n):
        a = ang[i, primary[i], :]
        fin = np.isfinite(a)
        if fin.sum() < 8:
            continue
        idx = np.arange(T)
        a = np.interp(idx, idx[fin], a[fin])
        v = np.gradient(a) * fs
        sp[i] = sparc(v, fs)
        jk[i] = np.nanmean(np.abs(np.gradient(v) * fs))
        per_t = np.abs(v)
        thr = 0.15 * (np.nanmax(per_t) + 1e-09)
        dur[i] = (per_t > thr).sum() / T
    out["A3_sparc"] = sp
    out["A3_jerk"] = jk
    out["A4_dur_frac"] = dur
    out["A4_dur_frames"] = dur * T
    return out
