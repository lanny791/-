import numpy as np


def softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def rank1(v):
    v = np.asarray(v, float)
    o = v.argsort(kind="mergesort")
    r = np.empty(len(v))
    r[o] = np.arange(1, len(v) + 1, dtype=float)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    s = np.zeros(len(cnt))
    np.add.at(s, inv, r)
    return (s / cnt)[inv]


def auc_bin(y, s):
    y = np.asarray(y).ravel()
    s = np.asarray(s, float).ravel()
    pos, neg = (y == 1, y == 0)
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan
    r = rank1(s)
    return float(
        (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())
    )


def auc_multi(y, P):
    v = [auc_bin((y == cc).astype(int), P[:, cc]) for cc in np.unique(y)]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else np.nan


def bal_acc(y, p):
    return float(np.mean([(p[y == cc] == cc).mean() for cc in np.unique(y)]))


def bal_fixed(y, p, n_classes):
    rec = []
    for cc in range(n_classes):
        m = y == cc
        rec.append(float((p[m] == cc).mean()) if m.any() else 0.0)
    return float(np.mean(rec))
