"""The comparison methods.  All of them use the same gauge stations, the same instruments and the same unlabeled archives as PETRICHOR."""

import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from core import *
from petri import small, Petrichor
import nets
from adages import XNAMES

T3 = np.arange(0, 17520, 3)


# ---------------------------------------------------------------- rules and label models (no rain record anywhere)
def ds(Lm, Lt, it=40, prior=0.25):
    q = sig(Lm.sum(1) - np.quantile(Lm.sum(1), 1 - prior))
    O, Ot = [np.stack([a == -1, a == 0, a == 1], 2).astype(float) for a in (Lm, Lt)]
    for _ in range(it):
        a1 = (np.einsum("n,njk->jk", q, O) + 1) / (q.sum() + 3)
        a0 = (np.einsum("n,njk->jk", 1 - q, O) + 1) / ((1 - q).sum() + 3)
        pi = np.clip(q.mean(), 0.02, 0.8)
        q = sig(logit(pi) + np.einsum("njk,jk->n", O, np.log(a1) - np.log(a0)))
    W = np.log(a1) - np.log(a0)
    return np.einsum("njk,jk->n", Ot, W), W


def metal(Lm):
    M = torch.as_tensor(Lm, dtype=torch.float32)
    O = (M.T @ M) / len(M)
    mu = torch.full((Lm.shape[1],), 0.3, requires_grad=True)
    o = torch.optim.Adam([mu], 0.02)
    m1 = M.mean(0)
    K = 1 - torch.eye(len(m1))
    for _ in range(600):
        l = (((O - torch.outer(m1, m1) - torch.outer(mu, mu)) * K) ** 2).sum() + 1e-3 * (
            (mu - 0.2) ** 2
        ).sum()
        o.zero_grad()
        l.backward()
        o.step()
    return np.arctanh(np.clip(mu.detach().numpy() / (np.abs(Lm).mean(0) + 1e-3), -0.9, 0.9))


def squid(Lm):
    c = Lm - Lm.mean(0)
    O = c.T @ c / len(c)
    J = len(O)
    a = np.zeros(J)
    for i in range(J):
        q = [
            abs(O[i, j] * O[i, k] / O[j, k])
            for j in range(J)
            for k in range(j)
            if j != i and k != i and abs(O[j, k]) > 5e-3
        ]
        a[i] = np.sqrt(np.median(q)) if q else 0
    return np.arctanh(np.clip(a / (np.abs(Lm).mean(0) + 1e-3), 0, 0.9))


def rules(d, target, seed=0):
    X, L, h = d.X, d.L.astype(np.float32), d.hist
    n = lambda k: X[:, :, XNAMES.index(k)]
    out = {}
    Pz, d3 = np.nan_to_num(n("Pz")), np.nan_to_num(n("dP3"))
    tr = np.sign(np.where(np.abs(d3) > 1.6, d3, 0))
    wd = np.degrees(np.arctan2(-n("u"), -n("v"))) % 360
    south = np.where(d.cl[:, 0] >= 0, 180, 0)[:, None]
    out["Cloud cover"] = np.nan_to_num(n("cc"), nan=4.0)
    out["Relative humidity"] = np.nan_to_num(n("RH"))
    out["Zambretti"] = np.where(tr < 0, 5 - 2 * Pz, np.where(tr > 0, 2 - 2 * Pz, 3 - 2 * Pz)) + 0.5 * np.cos(
        np.radians(wd - south)
    )
    out["Sayings, majority"] = L.sum(2)
    F = L[target][:, h].reshape(-1, d.J)[::3]
    wm, wsq = metal(F), squid(F)
    z = np.zeros((d.S, d.T), np.float32)
    W = {"ds": np.zeros((d.S, d.J, 3)), "metal": wm, "squid": wsq}
    for i in target:
        z[i], W["ds"][i] = ds(L[i, h], L[i])
    out["Dawid-Skene"] = z
    out["Snorkel"] = L @ wm
    out["FlyingSquid"] = L @ wsq
    return {k: v[target] for k, v in out.items()}, W


# ---------------------------------------------------------------- sequence networks
class GRUNet(nn.Module):
    def __init__(s, n_in, n_out, c=48):
        super().__init__()
        s.r = nn.GRU(n_in, c, 1, batch_first=True)
        s.o = nn.Sequential(nn.Linear(c, c), nn.ReLU(), nn.Linear(c, n_out))

    def forward(s, x):
        return s.o(s.r(x.transpose(1, 2))[0]).transpose(1, 2)


class PatchFormer(nn.Module):
    """Causal patch transformer: 3 h patches, attention over the last 72 h with a distance bias."""

    def __init__(s, n_in, n_out, c=48, heads=4, layers=2, span=24):
        super().__init__()
        s.e = nn.Linear(3 * n_in, c)
        s.L = nn.ModuleList(
            [
                nn.ModuleDict(
                    dict(
                        q=nn.Linear(c, 3 * c),
                        p=nn.Linear(c, c),
                        f=nn.Sequential(
                            nn.LayerNorm(c),
                            nn.Linear(c, 2 * c),
                            nn.GELU(),
                            nn.Dropout(0.1),
                            nn.Linear(2 * c, c),
                        ),
                        n=nn.LayerNorm(c),
                    )
                )
                for _ in range(layers)
            ]
        )
        s.o = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, n_out))
        s.h, s.span = heads, span
        s.b = nn.Parameter(torch.zeros(heads, span))

    def forward(
        s, x
    ):  # x [B, C, 3n]; output on the 3 h grid, repeated so that shapes match the hourly targets
        B, C, T = x.shape
        n = T // 3
        x = Fn.pad(x, (2, 0))[:, :, : 3 * n]
        z = s.e(x.transpose(1, 2).reshape(B, n, 3 * C))
        D = torch.arange(n)[:, None] - torch.arange(n)[None]
        ok = (D >= 0) & (D < s.span)
        bias = torch.where(ok, s.b[:, D.clamp(0, s.span - 1)], torch.tensor(-1e4))
        for l in s.L:
            q, k, v = l["q"](l["n"](z)).reshape(B, n, 3, s.h, -1).permute(2, 0, 3, 1, 4)
            z = z + l["p"](
                Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias[None])
                .transpose(1, 2)
                .reshape(B, n, -1)
            )
            z = z + l["f"](z)
        return s.o(z).transpose(1, 2).repeat_interleave(3, 2)


def at3(z):
    return z[:, :, ::3]


class Seq:
    """Sequence models on hourly channels; targets are 'any rain in the next 12 h' at every hour."""

    def __init__(s, d, F, wet, sky=True, seed=0):
        s.d = d
        ch = [i for i in range(21) if sky or i not in (11, 12)]
        s.F = torch.tensor(np.ascontiguousarray(F[:, :, ch].transpose(0, 2, 1)))
        s.y = torch.tensor(nets.ahead(wet, 12))[:, None]
        s.n = len(ch)
        s.seed = seed
        s.a, s.b = 720, 3 * ARCHIVE.stop  # hours of the training labels
        s.c = 8760 - 240  # predictions start 10 days before the test year

    def train(s, make, g, steps=300, crop=1440, bs=12, lr=3e-3):
        torch.manual_seed(s.seed)
        return nets.fit(
            make(),
            s.F[g][:, :, s.a : s.b],
            s.y[g][:, :, s.a : s.b],
            epochs=1,
            steps=steps,
            crop=crop,
            bs=bs,
            lr=lr,
            seed=s.seed,
        )

    @torch.no_grad()
    def predict(s, net, target, k=0):
        return s.pad(
            np.concatenate(
                [
                    at3(net(s.F[target[i : i + 16]][:, :, s.c :]))[:, k].numpy()
                    for i in range(0, len(target), 16)
                ]
            )
        )

    def pad(s, a):
        return np.concatenate([np.full((len(a), s.c // 3), np.nan, np.float32), a], 1)

    def adabn(s, net, target):
        out = []
        for i in target:
            m = copy.deepcopy(net)
            m.eval()
            for q in m.modules():
                if isinstance(q, nn.BatchNorm1d):
                    q.train()
                    q.momentum = 1.0
                    q.reset_running_stats()
                if isinstance(q, nn.Dropout):
                    q.eval()
            with torch.no_grad():
                m(s.F[[i]][:, :, s.a : s.b])
                m.eval()
                out.append(at3(m(s.F[[i]][:, :, s.c :]))[0, 0].numpy())
        return s.pad(np.stack(out))

    def tta(s, net, target, mode, steps=12, lr=1e-3):
        out = []
        r = np.random.default_rng(s.seed)
        for i in target:
            m = copy.deepcopy(net)
            m.train()
            [q.eval() for q in m.modules() if isinstance(q, nn.Dropout)]
            if mode == "tent":
                ps = [p for q in m.modules() if isinstance(q, nn.BatchNorm1d) for p in q.parameters()]
            else:
                ps = [p for k, p in m.named_parameters() if not k.startswith("o.")]
            o = torch.optim.Adam(ps, lr)
            for _ in range(steps):
                a = r.integers(s.a, s.b - 720, 6)
                x = torch.stack([s.F[i, :, q : q + 720] for q in a])
                p = torch.sigmoid(m(x)[:, 0, 240:]).clamp(1e-5, 1 - 1e-5)
                H = lambda p: -(p * p.log() + (1 - p) * (1 - p).log())
                l = H(p).mean() - (H(p.mean()) if mode == "shot" else 0)
                o.zero_grad()
                l.backward()
                o.step()
            m.eval()
            with torch.no_grad():
                out.append(at3(m(s.F[[i]][:, :, s.c :]))[0, 0].numpy())
        return s.pad(np.stack(out))

    def dann(s, g, target, steps=300, bs=12, crop=1440, lam=0.3):
        class GR(torch.autograd.Function):
            @staticmethod
            def forward(c, x):
                return x.view_as(x)

            @staticmethod
            def backward(c, gr):
                return -lam * gr

        torch.manual_seed(s.seed)
        r = np.random.default_rng(s.seed)
        net = nets.TCN(s.n, 1)
        D = nn.Sequential(nn.Conv1d(32, 32, 1), nn.ReLU(), nn.Conv1d(32, 1, 1))
        o = torch.optim.AdamW([*net.parameters(), *D.parameters()], 3e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=steps, pct_start=0.25)

        def feat(x):
            h = net.i(x)
            for b in net.b:
                h = b(h)
            return h

        for _ in range(steps):
            i, j = r.choice(g, bs // 2), r.choice(target, bs // 2)
            a = r.integers(s.a, s.b - crop, bs)
            x = torch.stack([s.F[q, :, k : k + crop] for q, k in zip([*i, *j], a)])
            y = torch.stack([s.y[q, :, k : k + crop] for q, k in zip(i, a)])
            h = feat(x)
            z = net.o(h[: bs // 2])
            m = torch.isfinite(y)
            dm = D(GR.apply(h))
            t = torch.zeros_like(dm)
            t[bs // 2 :] = 1
            l = Fn.binary_cross_entropy_with_logits(z[m], y[m]) + Fn.binary_cross_entropy_with_logits(dm, t)
            o.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            o.step()
            sch.step()
        net.eval()
        return net


# ---------------------------------------------------------------- Forecast + detect: forecast the air, then apply a detector to the forecast
def air(H, k=None):
    """Hourly state [S, T, 7] -> summary of the next 12 h relative to now, on the 3 h grid: [S, 5840, 72]."""
    T, Td, P, ws, wd, cc, ce = [H[:, :, i] for i in range(7)]
    dep = np.maximum(T - Td, 0)
    lce = np.log(np.minimum(np.nan_to_num(ce, nan=7600.0), 7600) + 30)
    n = H.shape[1]
    ix = lambda o: np.clip(T3 + o, 0, n - 1)
    o = []
    for q in range(1, 13):
        a = ix(q)
        o += [dep[:, a], cc[:, a], lce[:, a], ws[:, a], T[:, a] - T[:, T3], P[:, a] - P[:, T3]]
    return np.stack(o, 2).astype(np.float32)


def forecaster(sq, A, src, steps=400):
    """Causal TCN that predicts the 72 numbers of `air` from the past, trained without any rain record."""
    mu, sd = np.nanmean(A[src][:, 240:2912], (0, 1)), np.nanstd(A[src][:, 240:2912], (0, 1)) + 1e-6
    Y = torch.tensor(np.clip((A - mu) / sd, -6, 6)).transpose(1, 2)
    torch.manual_seed(sq.seed)
    r = np.random.default_rng(sq.seed)
    net = nets.TCN(sq.n, 72, c=48)
    o = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=steps, pct_start=0.25)
    for _ in range(steps):
        i = r.choice(src, 12)
        a = r.integers(240, 2912 - 480, 12)
        x = torch.stack([sq.F[q, :, 3 * k : 3 * k + 1440] for q, k in zip(i, a)])
        y = torch.stack([Y[q, :, k : k + 480] for q, k in zip(i, a)])
        z = net(x)[:, :, ::3]
        m = torch.isfinite(y)
        l = Fn.smooth_l1_loss(z[m], y[m])
        o.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
        sch.step()
    net.eval()
    return net, mu, sd


def forecast_air(sq, A, src, target, name):
    """Forecasts of the air at the target stations from ten days before the test year on.  They do not depend on the gauge stations and are stored for the other values of K."""
    f = f"{CACHE}/res/{name}.npy"
    if not os.path.exists(f):
        net, mu, sd = forecaster(sq, A, src)
        with torch.no_grad():
            z = [
                net(sq.F[target[i : i + 16]][:, :, sq.c :])[:, :, ::3].transpose(1, 2).numpy()
                for i in range(0, len(target), 16)
            ]
        t = f"{f[:-4]}_{os.getpid()}.npy"
        np.save(t, (np.concatenate(z) * sd + mu).astype(np.float32))
        os.replace(t, f)
    return np.load(f)


# ---------------------------------------------------------------- all methods for one selection of the gauge stations
def steps_for(k):
    return int(np.clip(40 * k**0.45, 40, 300))  # training length chosen on the development stations


def all_baselines(d, p, g, target, F, wet, H, seed=0, sky=True, pred_air=None, log=print, light=False):
    """p: a fitted Petrichor (used only for its lists of features)."""
    t0 = time.time()
    out = {}
    h, te = d.hist, d.test
    K = len(g)
    X = d.X[:, :, p.xi]
    Xg = np.concatenate([X, d.G[:, :, p.gi]], 2)
    fl = lambda A, ix, st=1: p.flat(A, ix, step=st)
    target = np.asarray(target)
    r = np.random.default_rng(1000 + seed)
    fo = r.permutation(len(target)) % 3
    m0 = boost(fl(X, g), fl(d.y, g), seed, **small(K))
    out["LightGBM"] = np.stack([logit(m0.predict(X[i])) for i in target])
    log("gbm", round(time.time() - t0))
    a, b = p.Z[g][:, h].reshape(-1, p.Z.shape[2]).astype(float), d.y[g][:, h].reshape(-1)
    f = np.isfinite(b)
    a, b = a[f], b[f]
    w = blr(a, b, np.zeros(a.shape[1]), 1.0, 20)
    out["Logistic regression"] = np.stack([p.Z[i] @ w[:-1] for i in target])
    # self-training: the predictions of LightGBM label the archives of the other stations
    f0 = np.stack([logit(m0.predict(X[i])) for i in range(d.S)])
    ps = sig(1.5 * (f0 - 0)).astype(np.float32)
    q = np.zeros((len(target), d.T))
    for k in range(3):
        tg, net = target[fo == k], target[fo != k]
        m = boost(
            np.concatenate([fl(X, g), fl(X, net, 2)]),
            np.concatenate([fl(d.y, g), fl(ps, net, 2)]),
            seed,
            min_child_samples=300,
        )
        for j, i in zip(np.where(fo == k)[0], tg):
            bi = logit(m.predict(X[i]))
            FF = np.c_[bi, p.Z[i]].astype(float)
            w = blr(
                FF[h],
                sig(1.5 * bi[h]),
                np.r_[1.0, np.zeros(FF.shape[1] - 1)],
                np.r_[5.0, np.full(FF.shape[1] - 1, 30.0)],
                12,
                wt=np.full(h.stop - h.start, 0.5),
            )
            q[j] = FF @ w[:-1] + w[-1]
    out["Self-training"] = q
    log("self", round(time.time() - t0))
    ev, U = np.linalg.eigh(np.cov(a.T) + 0.1 * np.eye(a.shape[1]))
    aw = (a - a.mean(0)) @ (U / np.sqrt(ev)) @ U.T
    q = []
    for i in target:
        zt = p.Z[i, h].astype(float)
        e2, U2 = np.linalg.eigh(np.cov(zt.T) + 0.1 * np.eye(zt.shape[1]))
        w = blr((aw @ (U2 * np.sqrt(e2)) @ U2.T)[::2], b[::2], np.zeros(a.shape[1]), 1.0, 12)
        q.append((p.Z[i] - zt.mean(0)) @ w[:-1])
    out["CORAL"] = np.stack(q)
    log("coral", round(time.time() - t0))
    # future-guided learning: a student learns from the mean of the rain record and a teacher that sees the next 12 h
    B = d.B[:, :, p.bi]
    blk = np.arange(h.stop - h.start) * 4 // (h.stop - h.start)
    oo = np.zeros((K, h.stop - h.start))
    for k in range(4):
        tr = blk != k
        yy = d.y[g][:, h][:, tr].reshape(-1)
        mm = boost(B[g][:, h][:, tr].reshape(-1, B.shape[2]), yy, seed, **small(K))
        oo[:, ~tr] = np.stack([mm.predict(B[i, h][~tr]) for i in g])
    yt = d.y[g][:, h]
    m = boost(fl(X, g), np.where(np.isfinite(yt), 0.5 * yt + 0.5 * oo, np.nan).reshape(-1), seed, **small(K))
    out["Future-guided learning"] = np.stack([logit(m.predict(X[i])) for i in target])
    log("fgl", round(time.time() - t0))
    if light:
        return out
    # sequence models
    sq = Seq(d, F, wet, sky, seed)
    st = steps_for(K)
    tcn = sq.train(lambda: nets.TCN(sq.n, 1), g, steps=st)
    out["TCN"] = sq.predict(tcn, target)
    log("tcn", round(time.time() - t0))
    out["AdaBN"] = sq.adabn(tcn, target)
    out["TENT"] = sq.tta(tcn, target, "tent")
    out["SHOT"] = sq.tta(tcn, target, "shot")
    log("tta", round(time.time() - t0))
    out["DANN"] = sq.predict(sq.dann(g, target, steps=max(st, 100)), target)
    out["GRU"] = sq.predict(sq.train(lambda: GRUNet(sq.n, 1), g, steps=st, bs=8, crop=960), target)
    out["Patch transformer"] = sq.predict(
        sq.train(lambda: PatchFormer(sq.n, 1), g, steps=st, lr=1e-3), target
    )
    log("seq", round(time.time() - t0))
    # forecast the air of the next 12 h, then detect rain in it
    if not sky:
        H = H.copy()
        H[:, :, 5] = 0
        H[:, :, 6] = 7600
    A = air(H)
    ex = X[:, :, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]
    RA = boost(fl(np.concatenate([A, ex], 2), g), fl(d.y, g), seed, **small(K))
    out["_detect in true air"] = np.stack(
        [logit(RA.predict(np.concatenate([A[i], ex[i]], 1))) for i in target]
    )
    Ah = forecast_air(sq, A, target, target, f"air_{'sky' if sky else 'basic'}_r{seed}")
    Ah = np.concatenate([np.full((len(Ah), sq.c // 3, Ah.shape[2]), np.nan, np.float32), Ah], 1)
    out["Forecast + detect"] = np.stack(
        [
            logit(RA.predict(np.concatenate([Ah[j], ex[i]], 1).astype(np.float32)))
            for j, i in enumerate(target)
        ]
    )
    log("air", round(time.time() - t0))
    if pred_air is not None:
        out["Chronos-Bolt + detect"] = np.stack(
            [
                logit(RA.predict(np.concatenate([pred_air[j], ex[i]], 1).astype(np.float32)))
                for j, i in enumerate(target)
            ]
        )
    return out
