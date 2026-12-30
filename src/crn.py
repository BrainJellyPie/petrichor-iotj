"""Independent network: stations of the U.S. Climate Reference Network join the network of ISD stations with temperature and humidity only,
and their weighing gauges provide the rain for the scores.  Arguments: build | K selection"""

import sys, os, glob, re, time
from petri import *
from multiprocessing import Pool
from build import (
    compile_votes,
    indicators,
    channels,
    describe,
    normals,
    hourly_normals,
    versus_hour,
    STEP,
    CH,
)

IX = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="h")
y23 = np.asarray(IX.year == 2023)


def table(path_a, path_b):
    c = [
        "wban",
        "d",
        "t",
        "ld",
        "lt",
        "v",
        "lon",
        "lat",
        "Tc",
        "T",
        "Tx",
        "Tn",
        "p",
        "s",
        "sf",
        "sx",
        "sxf",
        "sn",
        "snf",
        "st",
        "su",
        "suf",
        "sux",
        "suxf",
        "sun",
        "sunf",
        "rh",
        "rhf",
    ]
    o = []
    for p in (path_a, path_b):
        o.append(
            pd.read_csv(
                p, sep=r"\s+", header=None, names=c + [f"z{k}" for k in range(10)], dtype={"d": str, "t": str}
            )
        )
    a = pd.concat(o)
    a.index = pd.to_datetime(a.d + a.t, format="%Y%m%d%H%M")
    a = a[~a.index.duplicated()].reindex(IX)
    T = a["T"].where(a["T"] > -90).astype(float)
    rh = a.rh.where((a.rh > 0) & (a.rhf == 0)).astype(float).clip(2, 100)
    p = a.p.where(a.p >= 0).astype(float)
    return T, rh, p, float(a.lon.dropna().iloc[0]), float(a.lat.dropna().iloc[0])


def views(T, rh, lat, lon, full=None):
    """Same features as for the ISD stations; the instruments that a station does not have are held constant."""
    g = pd.DataFrame(index=IX)
    if full is None:
        q = np.log(rh / 100) + 17.625 * T / (243.04 + T)
        g["P"] = 1013.0
        g["T"] = T.ffill(limit=6)
        g["Td"] = (243.04 * q / (17.625 - q)).ffill(limit=6)
        g["Td"] = np.minimum(g.Td, g["T"])
        g["cc"] = 4.0
        g["ws"] = 2.0
        g["ce"] = 7600.0
        g["wd"] = 90.0
    else:
        g = full
    nm = normals(g, 2022)
    _, X1, H = compile_votes(g, lat, lon)
    _, X2, H2 = compile_votes(g, lat, lon, nm)
    sel = lambda u, v: np.where(y23[:, None], v, u)
    mon = IX.month.values
    C1, V1, sd, rng = indicators(H, mon)
    tab = hourly_normals(g, H, 2022)
    hr = np.round(H["lh"]).astype(int) % 24
    t = (
        pd.DataFrame(dict(m=mon[~y23], h=hr[~y23], r=rng[~y23]))
        .pivot_table(index="m", columns="h", values="r", aggfunc="mean")
        .reindex(index=range(1, 13), columns=range(24))
    )
    tab["rng"] = (
        t.interpolate(axis=1, limit_direction="both").interpolate(axis=0, limit_direction="both").values
    )
    sd = tuple(np.nanstd(versus_hour(a, hr, mon)[~y23]) for a in (H["dep"], H["T"], rng))
    C1, V1, _, _ = indicators(H, mon, None, sd)
    C2, V2, _, _ = indicators(H, mon, tab, sd)
    F = sel(channels(g, H, X1), channels(g, H2, X2, tab))
    k = IX.hour.values % STEP == 0
    B, XF = describe(sel(C1, C2), sel(X1, X2), F, k)
    return (
        XF,
        sel(H["G"], H2["G"])[k].astype(np.float32),
        B,
        sel(V1, V2)[k],
        F,
        g[["T", "Td", "P", "ws", "wd", "cc", "ce"]].values.astype(np.float32),
        H["RH"],
    )


def climate(T, Td, RH, lat, lon):
    m = pd.Series(T[~y23], IX[~y23])
    mo = m.groupby(m.index.month).mean()
    dr = m.resample("D").agg(lambda s: s.max() - s.min())
    return np.array(
        [
            lat,
            abs(lat),
            lon,
            m.mean(),
            mo.max() - mo.min(),
            dr.mean(),
            np.nanmean(RH[~y23]),
            np.nanstd(RH[~y23]),
            np.nanmean(Td[~y23]),
        ],
        np.float32,
    )


def one(f):
    try:
        T, rh, p, lon, lat = table(f, f.replace("-2022-", "-2023-"))
        c = (T.notna().mean(), rh.notna().mean(), p.notna().mean())
        n = len(p)
        cs = lambda a: np.r_[0, np.cumsum(a)]
        win = lambda a: cs(a)[np.minimum(np.arange(n) + 13, n)] - cs(a)[np.minimum(np.arange(n) + 1, n)]
        s = win(np.nan_to_num(p.values))
        y = (s >= 0.25).astype(np.float32)
        y[win(p.notna().values.astype(float)) < 9] = np.nan
        y = y[::3]
        h = 2920
        q = dict(
            name=os.path.basename(f)[14:-4],
            lat=lat,
            lon=lon,
            T=c[0],
            rh=c[1],
            p=c[2],
            wet=float(np.nanmean(y)),
            pos=int(np.nansum(y[h:])),
            pos0=int(np.nansum(y[:h])),
            known=float(np.isfinite(y).mean()),
        )
        if min(c) < 0.9 or q["pos"] < 60 or q["pos0"] < 20 or not 0.02 < q["wet"] < 0.75 or q["known"] < 0.85:
            return q, None
        X, G, B, V, F, H, RH = views(T, rh, lat, lon)
        return q, dict(
            X=X,
            G=G,
            B=B,
            V=V,
            F=F,
            H=H,
            y=y,
            mm=s[::3].astype(np.float32),
            cl=climate(H[:, 0], H[:, 1], RH, lat, lon),
        )
    except Exception as e:
        return dict(name=f, err=repr(e)[:200]), None


if __name__ == "__main__" and sys.argv[1] == "build":
    import threadpoolctl

    t0 = time.time()
    H = np.load(CACHE + "/hourly_state.npy", mmap_mode="r")
    v = np.load(CACHE + "/views.npz", allow_pickle=True)
    cl = v["cl"]
    # which columns depend on temperature and humidity alone: hold the other instruments constant at a few ISD stations and compare
    keep = None
    for i in (5, 60, 150, 250):
        g = pd.DataFrame(np.array(H[i]), columns=["T", "Td", "P", "ws", "wd", "cc", "ce"], index=IX).astype(
            float
        )
        a = views(None, None, cl[i, 0], cl[i, 1], g)
        g2 = g.copy()
        g2["P"] = 1013.0
        g2["ws"] = 2.0
        g2["wd"] = 90.0
        g2["cc"] = 4.0
        g2["ce"] = 7600.0
        b = views(None, None, cl[i, 0], cl[i, 1], g2)
        same = [
            np.array(
                [
                    np.allclose(np.nan_to_num(p[:, k], nan=-9), np.nan_to_num(q[:, k], nan=-9), atol=1e-4)
                    for k in range(p.shape[1])
                ]
            )
            for p, q in zip(a[:5], b[:5])
        ]
        keep = same if keep is None else [x & y for x, y in zip(keep, same)]
    print("columns kept", [int(k.sum()) for k in keep], [XFN[k] for k in np.where(keep[0])[0]][:30])
    fs = sorted(glob.glob(CACHE + "/crn/CRNH0203-2022-*.txt"))
    fs = [f for f in fs if os.path.exists(f.replace("-2022-", "-2023-"))]
    with Pool(1) as p:
        R = p.map(one, fs, chunksize=2)
    Q = pd.DataFrame([r[0] for r in R])
    Q.to_csv(CACHE + "/crn_quality.csv")
    ok = [r[1] for r in R if r[1] is not None]
    S = lambda k: np.stack([r[k] for r in ok])
    print(len(fs), "stations,", len(ok), "kept", round(time.time() - t0))
    RHi = lambda h: 100 * np.exp(
        17.625 * h[:, 1] / (243.04 + h[:, 1]) - 17.625 * h[:, 0] / (243.04 + h[:, 0])
    )
    ci = np.stack(
        [
            climate(np.array(H[i])[:, 0], np.array(H[i])[:, 1], RHi(np.array(H[i])), cl[i, 0], cl[i, 1])
            for i in range(len(cl))
        ]
    )
    np.savez(
        CACHE + "/crn.npz",
        **{k: S(k) for k in ("X", "G", "B", "V", "F", "H", "y", "mm", "cl")},
        names=np.array([r[0]["name"] for r in R if r[1] is not None]),
        kX=keep[0],
        kG=keep[1],
        kB=keep[2],
        kV=keep[3],
        kF=keep[4],
        cl_isd=ci,
    )
    print("DONE")


class Combined:
    """ISD stations first, reference stations after them; every column that needs another instrument is blank for all."""

    def __init__(s, c):
        v = np.load(CACHE + "/views.npz", allow_pickle=True)
        s.S0 = len(v["y"])
        L = lambda f, k, m: np.concatenate(
            [
                np.where(m, np.nan_to_num(np.load(f"{CACHE}/{f}.npy")), 0).astype(np.float32),
                np.where(m, np.nan_to_num(c[k]), 0).astype(np.float32),
            ]
        )
        s.X, s.G, s.B = L("X", "X", c["kX"]), L("G", "G", c["kG"]), L("B", "B", c["kB"])
        s.V = np.concatenate([np.where(c["kV"], v["V"], 0), np.where(c["kV"], c["V"], 0)]).astype(np.int8)
        s.y = np.concatenate([v["y"], c["y"]])
        s.cl = np.concatenate([c["cl_isd"], c["cl"]])
        s.S, s.T = s.y.shape
        s.J = s.G.shape[2]
        s.H = s.T // 2
        s.hist, s.test = slice(240, s.H - 4), slice(s.H, s.T - 5)


if __name__ == "__main__" and sys.argv[1] != "build":
    import baselines as bl, nets, torch
    from adages import XNAMES

    K, rep = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    nj = int(os.environ.get("OMP_NUM_THREADS", 1))
    torch.set_num_threads(nj)
    c = np.load(CACHE + "/crn.npz", allow_pickle=True)
    D = Combined(c)
    dev = np.load(CACHE + "/dev.npy")
    A, net = np.where(dev)[0], np.where(~dev)[0]
    target = np.arange(D.S0, D.S)
    g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
    h, te = D.hist, D.test
    bi = np.where(c["kB"])[0]

    class Thermo(Petrichor):
        def agreement(s):
            d, a, m = s.d, s.pool, np.where(c["kV"])[0]
            V = d.V[a][:, s.h][:, :, m]
            i3 = [list(m).index(k) for k in (1, 2, 8)]
            q0 = sig(1.2 * V[:, :, i3].sum(2) - 1.0)
            z, s.trust = em(V, q0, kernel(d.cl[a]), temper=0.7)
            s.em = sig(z)
            Y = np.full((d.S, d.T), np.nan, np.float32)
            Y[a, s.h] = s.em
            return s._train(s.bi, a, Y, 200, 0), s._train(s.bc, a, Y, 200, 1)

    p = Thermo(D, seed=rep, pool=A, nj=nj)
    p.bi = bi
    p.bc = np.array([k for k in bi if k in set(BC)])
    p.xi = np.arange(D.X.shape[2])
    p.read(g, D.y, need=np.r_[net, target], both_years=False)
    O = {}
    r = np.random.default_rng(1000 + rep)
    m, b = p.network(net, target)
    pas = p.climate_prior(net, r)
    O["shared"], O["first day"], O["full"], O["local rain record"] = [
        np.zeros((len(target), D.T), np.float32) for _ in range(4)
    ]
    for j, (i, b_) in enumerate(zip(target, b)):
        F = p.basis(i, b_)
        m0, lam = p.start(pas, D.cl[i])
        w = p.update(F[h], p.q[i, h], m0, lam)
        w2 = p.update(F[h], D.y[i, h], m0, lam)
        O["shared"][j], O["first day"][j], O["full"][j], O["local rain record"][j] = (
            b_,
            F @ m0,
            F @ w[:-1] + w[-1],
            F @ w2[:-1] + w2[-1],
        )
    R = {k: evaluate(D, target, o) for k, o in O.items()}
    R["detector"] = np.array([score(D.y[i, h], p.q[i, h]) for i in target])
    print(
        K,
        rep,
        "gauges",
        len(target),
        {k: np.nanmean(x, 0).round(4).tolist() for k, x in R.items()},
        round(time.time() - t0),
        flush=True,
    )
    if K:
        B = bl.all_baselines(D, p, g, target, None, None, None, rep, light=True, log=lambda *a: None)
        B["Relative humidity"] = D.X[target][:, :, XNAMES.index("RH")]
        v = np.load(CACHE + "/views.npz", allow_pickle=True)
        wet = np.load(CACHE + "/wet_hourly.npy")
        F = np.concatenate(
            [np.where(c["kF"], np.load(CACHE + "/channels.npy"), 0), np.where(c["kF"], c["F"], 0)]
        ).astype(np.float32)
        wet = np.concatenate([wet, np.zeros((len(target), wet.shape[1]), np.float32)])
        Hs = np.concatenate([np.load(CACHE + "/hourly_state.npy"), c["H"]])
        Hs[:, :, 2:] = np.array([1013.0, 2.0, 90.0, 4.0, 7600.0])
        sq = bl.Seq(D, F, wet, True, rep)
        O2 = {}
        tcn = sq.train(lambda: nets.TCN(sq.n, 1), g, steps=bl.steps_for(K))
        B["TCN"] = sq.predict(tcn, target)
        A_ = bl.air(Hs)
        ex = D.X[:, :, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]
        fl = lambda a, ix: a[ix][:, h].reshape(-1, a.shape[2])
        RA = boost(np.concatenate([fl(A_, g), fl(ex, g)], 1), D.y[g][:, h].reshape(-1), rep, **small(K))
        ne, mu, sd = bl.forecaster(sq, A_, np.r_[net, target])
        with torch.no_grad():
            Ah = (
                np.concatenate(
                    [
                        ne(sq.F[target[i : i + 16]][:, :, sq.c :])[:, :, ::3].transpose(1, 2).numpy()
                        for i in range(0, len(target), 16)
                    ]
                )
                * sd
                + mu
            )
        P = np.full((len(target), D.T), np.nan)
        s0 = sq.c // 3
        for j, i in enumerate(target):
            P[j, s0 : s0 + Ah.shape[1]] = logit(
                RA.predict(np.concatenate([Ah[j], ex[i, s0 : s0 + Ah.shape[1]]], 1).astype(np.float32))
            )
        B["Forecast + detect"] = P
        for k, x in B.items():
            R[k] = evaluate(D, target, x)
        print(
            {k: np.nanmean(x, 0).round(4).tolist() for k, x in R.items()},
            round(time.time() - t0),
            "DONE",
            flush=True,
        )
    pd.to_pickle(dict(R=R, g=g, names=c["names"], cl=c["cl"]), f"{CACHE}/res/crn_K{K}_r{rep}.pkl")
