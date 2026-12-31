"""Shared parts: data access, scores, climate kernel, expectation-maximization, Bayesian logistic regression, and boosted trees."""

import os, warnings, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
CACHE = os.environ.get("ADAGE_CACHE", "")
HZ = int(os.environ.get("ADAGE_HZ", 12))
CLOUD = 13  # climate index that needs a cloud sensor: the mean cloud cover


def archive(end, start=240):
    """Steps of 3 h whose labels are used for training if the first warning is given at step `end`.  The first 30 days start the running statistics.
    A label is left out if its detector needs a reading that is taken at the time of the first warning or later (18 h after the label for windows of 12 h).
    """
    return slice(start, (3 * end - 1 - round(18 * HZ / 12)) // 3 + 1)


ARCHIVE, SCORED = archive(2920), slice(2920, 5839 - HZ // 3)  # labels of 2022 and warnings of 2023


def indices(cl, sky=True):
    """Climate indices of the climate distance.  A station without a cloud sensor does not know its mean cloud cover."""
    return cl if sky else np.delete(cl, CLOUD, -1)


sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


class Data:
    def __init__(self, path=None):
        path = path or CACHE
        v = np.load(path + "/views.npz", allow_pickle=True)
        self.__dict__.update({k: v[k] for k in v.files})
        [setattr(self, c, np.load(f"{path}/{c}.npy")) for c in "XGB"]
        self.S, self.T, self.J = self.L.shape
        self.H = self.T // 2
        self.hist, self.test = ARCHIVE, SCORED

    def sub(self, ix):
        d = object.__new__(Data)
        d.__dict__.update(self.__dict__)
        for k in ("L", "X", "G", "B", "V", "y", "gz", "cl", "ids", "names", "pool", "ctry"):
            setattr(d, k, getattr(self, k)[ix])
        d.S = len(ix)
        return d


def score(y, p):
    f = np.isfinite(y) & np.isfinite(p)
    a = y[f]
    return (np.nan, np.nan) if a.std() == 0 else (roc_auc_score(a, p[f]), average_precision_score(a, p[f]))


def table(Y, P):
    return np.array([score(Y[i], P[i]) for i in range(len(Y))])


def onehot(V):
    return np.stack([V == -1, V == 0, V == 1], 3).astype(np.float32)


def kernel(cl, ref=None, bw=0.5, mu=None, sd=None, own=False):
    """Climate kernel between stations (rows) and reference stations (columns)."""
    ref = cl if ref is None else ref
    mu = ref.mean(0) if mu is None else mu
    sd = ref.std(0) + 1e-6 if sd is None else sd
    a, b = (cl - mu) / sd, (ref - mu) / sd
    K = np.exp(-((a[:, None] - b[None]) ** 2).mean(2) / bw)
    if ref is cl and not own:
        np.fill_diagonal(K, 0)
    K = K + 1e-12
    return K / K.sum(1, keepdims=True)


def em(V, q, K, it=25, kap=1500.0, temper=0.4, smooth=True, alpha=20.0, pin=None):
    """Hidden rain from the votes [S, T, M] by expectation-maximization; the vote probabilities of a station are drawn toward all stations and toward stations of similar climate."""
    O = onehot(V)
    S, M = len(V), V.shape[2]
    for _ in range(it):
        c1, c0 = np.einsum("st,stmo->smo", q, O, optimize=True), np.einsum(
            "st,stmo->smo", 1 - q, O, optimize=True
        )
        g1, g0 = c1.sum(0) + 1, c0.sum(0) + 1
        g1, g0 = g1 / g1.sum(1, keepdims=True), g0 / g0.sum(1, keepdims=True)
        n1, n0 = (c1 + alpha * g1) / (c1.sum(2, keepdims=True) + alpha), (c0 + alpha * g0) / (
            c0.sum(2, keepdims=True) + alpha
        )
        m1, m0 = 0.5 * g1 + 0.5 * np.einsum("ab,bmo->amo", K, n1), 0.5 * g0 + 0.5 * np.einsum(
            "ab,bmo->amo", K, n0
        )
        p1, p0 = (c1 + kap * m1) / (c1.sum(2, keepdims=True) + kap), (c0 + kap * m0) / (
            c0.sum(2, keepdims=True) + kap
        )
        W = np.log(p1) - np.log(p0)
        pi = np.clip(q.mean(1, keepdims=True), 0.02, 0.7)
        z = temper * np.einsum("stmo,smo->st", O, W, optimize=True) + logit(pi)
        if smooth:
            z = 0.5 * z + 0.25 * (np.c_[z[:, :1], z[:, :-1]] + np.c_[z[:, 1:], z[:, -1:]])
        q = sig(z)
    return z, W


def blr(F, t, m0, lam, it=20, wt=None, b0=0.0):
    """Logistic regression on labels between 0 and 1 with a Gaussian prior N(m0, 1/lam); returns weights and intercept."""
    n, k = F.shape
    w = np.r_[m0, b0]
    Z = np.c_[F, np.ones(n)]
    P0 = np.diag(np.r_[np.broadcast_to(lam, (k,)), 1e-3])
    wt = np.ones(n) if wt is None else wt
    w0 = np.r_[m0, 0.0]
    obj = lambda w: (wt * np.logaddexp(0, Z @ w)).sum() - (wt * t) @ (Z @ w) + 0.5 * (w - w0) @ P0 @ (w - w0)
    f0 = obj(w)
    for _ in range(it):
        p = sig(Z @ w)
        step = np.linalg.solve(
            (Z * (wt * (p * (1 - p) + 1e-6))[:, None]).T @ Z + P0, Z.T @ (wt * (p - t)) + P0 @ (w - w0)
        )
        a = 1.0
        f1 = obj(w - step)
        while f1 > f0 + 1e-9 * abs(f0) and a > 1e-3:
            a /= 2
            f1 = obj(w - a * step)  # halve the step as long as it would increase the objective
        w = w - a * step
        f0 = f1
        if np.abs(a * step).max() < 1e-5:
            break
    return w


GB = dict(
    objective="cross_entropy",
    n_estimators=250,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.7,
    subsample_freq=1,
    colsample_bytree=0.6,
    min_child_samples=200,
    verbose=-1,
    n_jobs=int(os.environ.get("OMP_NUM_THREADS", 2)),
    force_row_wise=True,
)


def boost(X, t, seed=0, **kw):
    f = np.isfinite(t)
    return lgb.LGBMRegressor(**{**GB, "random_state": seed, **kw}).fit(X[f], t[f])


zs = lambda a: (a - np.nanmean(a, -1, keepdims=True)) / (np.nanstd(a, -1, keepdims=True) + 1e-9)
