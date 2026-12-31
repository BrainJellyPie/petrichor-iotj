"""PETRICHOR: past-rain detector, shared forecaster, climate prior and local update.
Names: read = train the detector and label the archives, date = hindsight labels, memory = recent rain from the real-time detector, network = shared forecaster,
climate_prior = deviations of the local models as a function of climate, start = climate prior of a station, update = local update.
"""

import numpy as np
from core import *
from build import BNAMES, BSKY, BCN, XFN, XFSKY, WSKY
from adages import SKY

BC, BI = np.array(BCN), np.arange(len(BNAMES))
NOSKY_B, NOSKY_BC = np.where(~BSKY)[0], np.array([i for i in BCN if not BSKY[i]])
NOSKY_X, NOSKY_G = np.where(~XFSKY)[0], np.where(~SKY)[0]


def small(k, **kw):
    return {**dict(num_leaves=15, min_child_samples=int(np.clip(20 * k, 30, 200)), n_estimators=250), **kw}


class Petrichor:
    def __init__(s, d, sky=True, seed=0, say=True, past=True, nj=2, pool=None, simple=False):
        s.pool = np.arange(d.S) if pool is None else np.asarray(pool)
        s.d, s.sky, s.seed, s.say, s.past, s.nj = d, sky, seed, say, past, nj
        s.bi = BI if sky else NOSKY_B
        s.bc = BC if sky else NOSKY_BC
        s.bi, s.bc = (s.bi[s.bi < 10], s.bc[s.bc < 10]) if simple else (s.bi, s.bc)
        s.xi = np.arange(len(XFN)) if sky else NOSKY_X
        s.gi = np.arange(d.J) if sky else NOSKY_G
        X = d.X[:, :, s.xi[s.xi < 26]]
        a = X[:, d.hist]  # the scaling is learned from the archive only
        s.mu, s.sd = np.nanmean(a, (0, 1)), np.nanstd(a, (0, 1)) + 1e-6
        s.Z = np.nan_to_num(np.clip((X - s.mu) / s.sd, -5, 5)).astype(np.float32)
        s.h, s.te = d.hist, d.test
        s.cl = indices(d.cl, sky)

    def flat(s, A, ix, sl=None, step=1):
        a = A[ix][:, sl or s.h][:, ::step]
        return a.reshape(-1, *A.shape[2:])

    # ---- 1. past-rain detector -------------------------------------------------------------------------------------------------------------
    def _train(s, cols, src, Y, k, seed):
        st = max(1, len(src) // 60)
        return boost(
            s.flat(s.d.B[:, :, cols], src, step=st), s.flat(Y, src, step=st), seed, **small(k, n_jobs=s.nj)
        )

    def agreement(s):
        """Agreement of the ten indicators: expectation-maximization combines their votes, and tree models learn the result from all features."""
        key = f"{CACHE}/res/agree_{'sky' if s.sky else 'basic'}_{len(s.bi)}_{os.environ.get('ADAGE_HZ', 12)}_{len(s.pool)}.pkl"  # the same for all selections of the gauge stations
        if os.path.exists(key):
            s.em, s.trust, a, b = pd.read_pickle(key)
            return a, b
        d, a = s.d, s.pool
        V = d.V[a][:, s.h] if s.sky else d.V[a][:, s.h][:, :, ~WSKY]
        i3 = [0, 4, 6] if s.sky else [1, 3]
        q0 = sig(1.2 * V[:, :, i3].sum(2) - 1.5)
        z, s.trust = em(V, q0, kernel(s.cl[a]), temper=0.7)
        s.em = sig(z)
        Y = np.full((d.S, d.T), np.nan, np.float32)
        Y[a, s.h] = s.em
        m = s._train(s.bi, a, Y, 200, 0), s._train(s.bc, a, Y, 200, 1)
        pd.to_pickle((s.em, s.trust, *m), key)
        return m

    def read(s, g, y, a=None, need=None, both_years=True):
        """Detector from the gauge stations g with labels y [S, T]; the agreement of the indicators counts as much as one gauge station."""
        d, g = s.d, np.asarray(g, int)
        s.g, s.y = g, y
        s.a = 1 / (1 + len(g)) if a is None else a
        s.models = []
        if s.a > 0:
            s.models.append((s.a, *s.agreement()))
        if len(g) and s.a < 1:
            s.models.append(
                (1 - s.a, s._train(s.bi, g, y, len(g), s.seed), s._train(s.bc, g, y, len(g), s.seed + 1))
            )
        need = np.arange(d.S) if need is None else np.union1d(need, g).astype(int)
        hi = slice(None) if both_years else slice(0, s.h.stop)
        s.q, s.M = np.full((d.S, d.T), np.nan, np.float32), np.zeros((d.S, d.T, 3), np.float32)
        for k in range(0, len(need), 24):  # batches of stations keep the tree predictions fast
            c = need[k : k + 24]
            b = d.B[c][:, hi]
            s.q[c, hi] = s.date(b.reshape(-1, b.shape[2])).reshape(len(c), -1)
            s.M[c] = s.memory_many(d.B[c])
        s.XF = np.concatenate(
            [d.X[:, :, s.xi]] + ([d.G[:, :, s.gi]] if s.say else []) + ([s.M] if s.past else []), 2
        )
        return s

    def date(s, B):
        return sig(sum(a * logit(m.predict(B[:, s.bi])) for a, m, _ in s.models)).astype(
            np.float32
        )  # probability that rain fell in the 12 h after each step

    def memory(s, B):
        return s.shifts(
            sum(a * logit(m.predict(B[:, s.bc])) for a, _, m in s.models)
        )  # recent rain: windows that end 0, 12 and 24 h ago

    def memory_many(s, B):
        n, T, q = B.shape
        c = sum(a * logit(m.predict(B[:, :, s.bc].reshape(n * T, -1))) for a, _, m in s.models).reshape(n, T)
        return np.stack([s.shifts(c[i]) for i in range(n)])

    @staticmethod
    def shifts(c):
        k = int(os.environ.get("ADAGE_HZ", 12)) // 3
        sh = lambda k: np.r_[np.repeat(c[:1], k), c[:-k]]
        return np.stack([sh(k), sh(2 * k), sh(3 * k)], 1).astype(np.float32)

    # ---- 2. shared forecaster -------------------------------------------------------------------------------------------------
    def network(s, net, target=(), lab=None, step=2, **kw):
        """Forecaster from the gauge stations (rain record) and the stations net without a gauge (hindsight labels)."""
        net = np.asarray(net, int)
        lab = s.q if lab is None else lab
        X, t = [s.flat(s.XF, net, step=step)], [s.flat(lab, net, step=step)]
        if len(s.g):
            X.append(s.flat(s.XF, s.g, step=step))
            t.append(s.flat(s.y, s.g, step=step))
        m = boost(
            np.concatenate(X),
            np.concatenate(t),
            s.seed + 2,
            **{**dict(n_estimators=250, min_child_samples=300, n_jobs=s.nj), **kw},
        )
        return m, np.stack([logit(m.predict(s.XF[i])) for i in target]) if len(target) else None

    # ---- 3. climate prior ----------------------------------------------------------------------------------------------------
    def basis(s, i, b):
        return s.basis_of(b, s.d.X[i], s.d.G[i], s.M[i])

    def basis_of(s, b, X, G, M):
        Z = np.nan_to_num(np.clip((X[:, s.xi[s.xi < 26]] - s.mu) / s.sd, -5, 5))
        return np.concatenate(
            [b[:, None], Z] + ([G[:, s.gi]] if s.say else []) + ([M] if s.past else []), 1
        ).astype(float)

    def climate_prior(s, net, r, lab=None, bw=0.35, eta=0.5):
        """Deviations of the local models from a forecaster that has not seen the station."""
        lab = s.q if lab is None else lab
        h = r.permutation(len(net)) % 2
        w, idx = [], []
        for k in (0, 1):
            m, b = s.network(net[h == k], net[h != k], lab=lab, n_estimators=200)
            for i, bi in zip(net[h != k], b):
                F = s.basis(i, bi)[s.h]
                t = lab[i, s.h]
                f = np.isfinite(t)
                w.append(
                    blr(
                        F[f],
                        t[f],
                        np.r_[1.0, np.zeros(F.shape[1] - 1)],
                        np.r_[5.0, np.full(F.shape[1] - 1, 30.0)],
                        12,
                        wt=np.full(f.sum(), eta),
                    )[:-1]
                )
                idx.append(i)
        dv = np.array(w)
        dv[:, 0] -= 1
        cl = s.cl[idx]
        res = dv - kernel(cl, bw=bw) @ dv
        s.dv, s.didx = dv, np.array(idx)
        s.bw = bw
        return dv, cl, 1 / (res.var(0) + 1e-5)

    def start(s, pas, cl):
        dv, ref, lam = pas
        m = kernel(cl[None], ref, bw=s.bw)[0] @ dv
        m[0] += 1
        return m, lam

    # ---- 4. local update --------------------------------------------------------------------------------------------------------
    @staticmethod
    def update(F, t, m0, lam, eta=0.5):
        f = np.isfinite(t)
        return blr(F[f], t[f], m0, lam, 12, wt=np.full(f.sum(), eta)) if f.sum() > 3 else np.r_[m0, 0.0]

    def run(s, target, seed=0, folds=3, lab=None, keep=False, extras=True, use_net=True):
        """The target stations are divided into three groups, and each group receives models from the other two.  Returns a dict of log-odds [len(target), T]."""
        target = np.asarray(target)
        r = np.random.default_rng(1000 + seed)
        fo = r.permutation(len(target)) % folds
        lab = s.q if lab is None else lab
        names = (
            ["full", "shared", "first day", "no climate prior", "local rain record"]
            if extras
            else ["full", "shared", "first day"]
        )
        O = {k: np.zeros((len(target), s.d.T), np.float32) for k in names}
        s.kept = dict(
            target=target,
            fold=fo,
            model=[],
            pas=[],
            w=np.zeros(
                (len(target), 1 + s.Z.shape[2] + (len(s.gi) if s.say else 0) + (3 if s.past else 0) + 1)
            ),
        )
        for f in range(folds):
            tg, net = target[fo == f], target[fo != f] if use_net else target[:0]
            m, b = s.network(net, tg, lab=lab, **({} if use_net else small(len(s.g))))
            pas = s.climate_prior(target[fo != f], r, lab=lab) if use_net else None
            s.kept["model"].append(m)
            s.kept["pas"].append(pas)
            for j, i, bi in zip(np.where(fo == f)[0], tg, b):
                F = s.basis(i, bi)
                k = F.shape[1] - 1
                flat0, lam0 = np.r_[1.0, np.zeros(k)], np.r_[5.0, np.full(k, 30.0)]
                m0, lam = s.start(pas, s.cl[i]) if pas else (flat0, lam0)
                w = s.update(F[s.h], lab[i, s.h], m0, lam)
                O["shared"][j] = bi
                O["first day"][j] = F @ m0
                O["full"][j] = F @ w[:-1] + w[-1]
                s.kept["w"][j] = w
                if extras:
                    w1 = s.update(F[s.h], lab[i, s.h], flat0, lam0)
                    O["no climate prior"][j] = F @ w1[:-1] + w1[-1]
                    w2 = s.update(F[s.h], s.y[i, s.h] if s.y is not None else lab[i, s.h], m0, lam)
                    O["local rain record"][j] = F @ w2[:-1] + w2[-1]
        return O


def evaluate(d, target, P, sl=None, y=None):
    sl = sl or d.test
    y = d.y if y is None else y
    return np.array([score(y[i, sl], P[j][sl]) for j, i in enumerate(target)])
