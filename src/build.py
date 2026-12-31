"""Hourly tables -> arrays on a grid of 3 h: votes of the sayings (L, G), features of the detector (B), votes of the ten indicators (V),
inputs of the forecaster (X), climate indices (cl), labels from present-weather reports (y) and from gauge totals (gz).
Stations that do not meet the conditions on completeness and agreement of the rain records are left out (table in quality.csv).
"""

import os, sys, json, numpy as np, pandas as pd
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adages import compile_votes, KEYS, XNAMES, XSKY, trail, lag

CACHE = os.environ["ADAGE_CACHE"]
LIST = CACHE + "/candidates.csv"  # from stations.py; without it, the 284 stations of the article
if not os.path.exists(LIST):
    LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "stations.csv")
HZ = int(os.environ.get("ADAGE_HZ", 12))
STEP = 3
OUT = CACHE if HZ == 12 else f"{CACHE}/hz{HZ}"
fut = (
    lambda s, w, f, lo=1: getattr(pd.Series(np.asarray(s, float)[::-1]).rolling(w, min_periods=lo), f)()[::-1]
    .shift(-1)
    .values
)


def load(i, lat, lon):
    o = pd.read_parquet(f"{CACHE}/hourly/{i}.parquet").set_index("time")
    cov = o.notna().mean()
    use = "slp" if cov.slp >= 0.9 or cov.slp >= cov.alt else "alt"
    g = pd.DataFrame(index=o.index)
    g["P"] = o[use]
    g["P"] = g.P.where(
        ((g.P - g.P.rolling(24 * 9, min_periods=24).median()).abs() < 45)
        | (g.P.rolling(24 * 9, min_periods=1).count() < 24)
    )
    for c in ("T", "Td", "cc", "ws"):
        g[c] = o[c]
    g["ce"] = o.ce
    g["T"] = g["T"].where(
        ((g["T"] - g["T"].rolling(49, min_periods=8).median()).abs() < 25)
        | (g["T"].rolling(49, min_periods=1).count() < 8)
    )
    g["Td"] = g.Td.where(g.Td <= g["T"] + 0.6)
    u, v = -np.sin(np.radians(o.wd)) * o.ws, -np.cos(np.radians(o.wd)) * o.ws
    u = u.where(o.ws > 0, 0.0).where(o.ws.notna())
    v = v.where(o.ws > 0, 0.0).where(o.ws.notna())
    u, v = u.ffill(limit=6), v.ffill(limit=6)
    for c in ("P", "T", "Td", "ws"):
        g[c] = g[c].ffill(limit=6)  # gaps are filled from the past only
    g["cc"] = g.cc.ffill(limit=5)
    g["ce"] = g.ce.ffill(limit=5)
    g["wd"] = np.where(g.ws > 0, np.degrees(np.arctan2(-u, -v)) % 360, np.nan)
    q = {c: g[c].notna().mean() for c in ("P", "T", "Td", "ws", "cc")}
    q.update(psrc=use, rawT=cov["T"])
    return g, o, q


def normals(g, year):
    """Monthly means and spreads of one earlier year: used instead of a published climatology."""
    h = g[g.index.year == year]
    T, Td = h["T"], h.Td
    RH = np.minimum(100, 100 * np.exp(17.625 * Td / (243.04 + Td) - 17.625 * T / (243.04 + T)))
    a = pd.DataFrame(dict(P=h.P, RH=RH, ws=h.ws, T=T, d3=h.P.diff(3)))
    m = a.groupby(a.index.month)
    M, S = m.mean().reindex(range(1, 13)), m.std().reindex(range(1, 13))
    M, S = M.fillna(M.mean()), S.fillna(S.mean())
    return {c: (M[c].values, S[c].values) for c in a}


def hourly_normals(g, H, year):
    """Month x hour tables of temperature and dew-point depression for one earlier year."""
    k = g.index.year == year
    hr = np.round(H["lh"]).astype(int) % 24
    d = pd.DataFrame(dict(m=g.index.month[k], h=hr[k], T=H["T"][k], dep=H["dep"][k]))
    r = {}
    for c in ("T", "dep"):
        t = d.pivot_table(index="m", columns="h", values=c, aggfunc="mean").reindex(
            index=range(1, 13), columns=range(24)
        )
        t = t.interpolate(axis=1, limit_direction="both").interpolate(axis=0, limit_direction="both")
        r[c] = t.values
    return r


def versus_hour(a, hr, mon, table=None, days=30, k0=7, lo=5):
    """a minus its own usual value at this hour: trailing 30-day mean of the same hour, started from the normal when there is one."""
    s = pd.Series(a)
    g = s.groupby(hr)
    m = g.transform(lambda x: x.rolling(days, min_periods=1).mean()).values
    n = g.transform(lambda x: x.rolling(days, min_periods=1).count()).values
    if table is None:
        m = np.where(n >= lo, m, np.nan)
        return a - m
    p = table[mon - 1, hr]
    return a - (k0 * p + n * np.nan_to_num(m)) / (k0 + n)


WIT = [
    "damp covered hours",
    "damper than its hour",
    "cooler than its hour",
    "sky stays covered",
    "near saturation in wind",
    "trough passes",
    "low cloud base",
    "evaporative cooling step",
    "flattened daily warmth",
    "moist surge",
]
WSKY = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 0], bool)


def wetbulb(T, RH):
    RH = np.clip(RH, 5, 100)
    return (
        T * np.arctan(0.151977 * np.sqrt(RH + 8.313659))
        + np.arctan(T + RH)
        - np.arctan(RH - 1.676331)
        + 0.00391838 * RH**1.5 * np.arctan(0.023101 * RH)
        - 4.686035
    )


def indicators(h, mon, tab=None, sd=None):
    """The ten physical indicators of rain in the 12 h after each hour: strengths [n, 10] and votes of 1, 0 or -1."""
    lh, dep, RH, P, T, Td, ws, cc, ce = (h[k] for k in ("lh", "dep", "RH", "P", "T", "Td", "ws", "cc", "ce"))
    hr = np.round(lh).astype(int) % 24
    tb = tab or {}
    dn, tn = versus_hour(dep, hr, mon, tb.get("dep")), versus_hour(T, hr, mon, tb.get("T"))
    sdn, stn, sdr = sd if sd else (np.nanstd(dn), np.nanstd(tn), None)
    wet = ((dep < 2.2) & (cc >= 7) & (ce < 1500) & (ws > 0.5)).astype(float)
    a, b, c, e, r, lo = (
        fut(wet, HZ, "sum"),
        fut(dn, HZ, "mean"),
        fut(tn, HZ, "mean") - tn,
        fut(cc, HZ, "mean"),
        fut(np.where(ws > 0.5, RH, np.nan), HZ, "max"),
        fut(ce, HZ, "min"),
    )
    d3 = P - lag(P, 3)
    hf = HZ // 2
    down, up = fut(d3, hf, "min"), np.r_[fut(d3, HZ - hf, "max")[hf:], np.full(hf, np.nan)]
    tro = np.minimum(-down, up)
    Tw = wetbulb(T, RH)
    k = 2
    dT, dTd, dTw = T - lag(T, k), Td - lag(Td, k), Tw - lag(Tw, k)
    ev = np.where((dT < 0) & (dTd > 0), np.minimum(-dT, 2 * dTd + 0.5) - 1.0 * np.abs(dTw), 0)
    ev = np.maximum(ev, 0)
    s = fut(ev, HZ, "max")
    rng = fut(T, HZ, "max") - fut(T, HZ, "min")
    rg = versus_hour(rng, hr, mon, tb.get("rng"))
    sdr = sdr or np.nanstd(rg)
    rn = rg / sdr
    mo = fut(Td, HZ, "max") - Td
    C = np.stack([a, -b / sdn, -c / stn, e, r, tro, -np.minimum(lo, 3000.0) / 1000, s, -rn, mo], 1).astype(
        np.float32
    )

    def tri(w, d):
        x = np.zeros(len(w), np.int8)
        x[np.nan_to_num(np.asarray(w, float)) > 0] = 1
        x[np.nan_to_num(np.asarray(d, float)) > 0] = -1
        return x

    with np.errstate(invalid="ignore"):
        W = np.stack(
            [
                tri(a >= 2, a == 0),
                tri(b < -0.6 * sdn, b > 0.4 * sdn),
                tri(c < -1.5, c > 1.5),
                tri(e >= 7, e <= 3.5),
                tri(r >= 95, r < 80),
                tri(tro > 0.5, tro < -5),
                tri(lo < 600, lo > 3000),
                tri(s >= 1.5, s <= 0),
                tri(rn < -0.6, rn > 0.6),
                tri(mo > 3, mo < 0.3),
            ],
            1,
        )
    return C, W, (sdn, stn, sdr), rng


def channels(g, H, X, tab=None):
    """Hourly quantities that enter the models at several times; all running means use only the past."""
    T, Td, P, ws = (g[c].values.astype(float) for c in ("T", "Td", "P", "ws"))
    cc, ce = H["cc"], H["ce"]
    RH, dep = H["RH"], H["dep"]
    hr = np.round(H["lh"]).astype(int) % 24
    mon = g.index.month.values
    tb = tab or {}
    nT, nD = versus_hour(T, hr, mon, tb.get("T")), versus_hour(dep, hr, mon, tb.get("dep"))
    n = lambda i: X[:, XNAMES.index(i)]
    Tw = wetbulb(T, RH)
    hi = np.minimum(np.nan_to_num(ce, nan=7600.0), 7600)
    F = np.stack(
        [
            T / 15,
            Td / 15,
            dep / 5,
            RH / 50 - 1,
            n("RHz"),
            n("Pz"),
            n("dP3") / 2,
            n("dP24") / 8,
            n("u") / 5,
            n("v") / 5,
            ws / 5,
            cc / 4 - 1,
            np.log(hi + 30) / 3 - 2,
            nT / 4,
            nD / 3,
            (T - lag(T, 1)) / 2,
            (Td - lag(Td, 1)) / 2,
            (Tw - lag(Tw, 1)) / 2,
            n("sinh"),
            n("cosh"),
            n("season"),
        ],
        1,
    )
    return np.clip(np.nan_to_num(F), -6, 6).astype(np.float32)


CH = [
    "T",
    "Td",
    "dep",
    "RH",
    "RHz",
    "Pz",
    "dP3",
    "dP24",
    "u",
    "v",
    "ws",
    "cloud",
    "base",
    "T vs hour",
    "dep vs hour",
    "dT1",
    "dTd1",
    "dTw1",
    "sinh",
    "cosh",
    "season",
]


def rain(o):
    """Twelve-hour rain labels, used for scoring only: y from present-weather reports, g from gauge totals; plus the agreement of the two records."""
    n = len(o)
    w = np.nan_to_num(o.wet.values)
    known = (o.nrep.values > 0).astype(float)
    hod = o.index.hour.values
    cs = lambda a: np.r_[0, np.cumsum(a)]
    win = lambda a, h=HZ: cs(a)[np.minimum(np.arange(n) + 1 + h, n)] - cs(a)[np.minimum(np.arange(n) + 1, n)]
    sh = lambda a, k: np.r_[a[k:], np.full(k, np.nan)]
    y = (win(w) > 0).astype(np.float32)
    y[win(known) < 0.75 * HZ] = np.nan
    R = {}
    for p in (
        6,
        12,
        24,
    ):  # many services leave out zero totals: fill them at the hours when this station does report
        r = o[f"r{p}"].values.astype(float).copy()
        f = np.isfinite(r)
        if f.sum() > 40 and (r[f] >= 0.25).mean() > 0.75:
            for h in range(24):
                m = hod == h
                if f[m].mean() > 0.04:
                    r[m & ~f & (known > 0)] = 0.0
        R[p] = r
    r1 = o.r1.values
    f1 = np.isfinite(r1)
    g12, g6 = sh(R[12], 12), sh(R[6], 6) + sh(R[6], 12)
    g1 = np.where(win(f1.astype(float)) >= 11, win(np.nan_to_num(r1)), np.nan)
    g = np.where(np.isfinite(g12), g12, np.where(np.isfinite(g6), g6, g1)).astype(np.float32)
    y24 = (win(w, 24) > 0).astype(float)
    y24[win(known, 24) < 18] = np.nan
    return y, g, y24, sh(R[24], 24)


def agree(a, b):
    from sklearn.metrics import cohen_kappa_score

    f = np.isfinite(a) & np.isfinite(b)
    return (
        (int(f.sum()), cohen_kappa_score(a[f], b[f] >= 0.25))
        if f.sum() > 50 and a[f].std() > 0 and (b[f] >= 0.25).std() > 0
        else (int(f.sum()), np.nan)
    )


CHA, CHL = [2, 3, 4, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17], [2, 4, 5, 8, 9, 11, 12, 13]
SUMM = (
    (3, "max"),
    (3, "mean"),
    (14, "min"),
    (14, "mean"),
    (11, "mean"),
    (11, "max"),
    (12, "min"),
    (12, "mean"),
    (13, "min"),
    (15, "min"),
    (17, "min"),
    (17, "max"),
    (16, "max"),
    (10, "max"),
    (6, "min"),
    (6, "max"),
)
SC = HZ / 12
OFF, LAGS = [-3] + [int(round(o * SC)) for o in (0, 2, 4, 6, 8, 10, 12, 15, 18)], [-3, -6, -12, -24]
XB = ["RH", "T", "sinh", "cosh", "season", "cc", "ceil"]
BNAMES = WIT + [f"{f} {CH[c]}" for c, f in SUMM] + [f"{CH[c]}@{o:+d}h" for o in OFF for c in CHA] + XB
BSKY = np.array(
    list(WSKY)
    + [c in (11, 12) for c, f in SUMM]
    + [c in (11, 12) for o in OFF for c in CHA]
    + [x in ("cc", "ceil") for x in XB]
)
BCN = [
    i for i, n in enumerate(BNAMES) if not n.endswith((f"@{OFF[-1]:+d}h", f"@{OFF[-2]:+d}h"))
]  # features of the real-time detector: without the readings 15 and 18 h after the hour
XFN = XNAMES + [f"{CH[c]}@{o:+d}h" for o in LAGS for c in CHL]
XFSKY = np.array(list(XSKY) + [c in (11, 12) for o in LAGS for c in CHL])


def describe(C, X, F, k):
    """Features of the detector around each step of 3 h and inputs of the forecaster, which use only the past."""
    ix = np.where(k)[0]
    n = len(F)
    at = lambda o: F[np.clip(ix + o, 0, n - 1)]
    w = np.stack([at(o) for o in range(1, HZ + 1)], 1)
    B = np.concatenate(
        [C[k], np.stack([getattr(w[:, :, c], f)(1) for c, f in SUMM], 1)]
        + [at(o)[:, CHA] for o in OFF]
        + [X[k][:, [XNAMES.index(x) for x in XB]]],
        1,
    )
    return B.astype(np.float32), np.concatenate([X[k]] + [at(o)[:, CHL] for o in LAGS], 1).astype(np.float32)


def one(a):
    i, lat, lon, elev = a
    try:
        g, o, q = load(i, lat, lon)
        if min(q["P"], q["T"], q["Td"], q["ws"]) < 0.9 or q["cc"] < 0.75 or q["rawT"] < 0.75:
            return i, q, None
        nm = normals(g, 2022)
        L1, X1, H = compile_votes(g, lat, lon)
        L2, X2, H2 = compile_votes(g, lat, lon, nm)
        y23 = g.index.year == 2023
        whole = np.arange(len(g)) < (~y23).sum() - HZ  # hours of 2022 whose window ends in 2022
        sel = lambda u, v: np.where(y23[:, None], v, u)
        mon = g.index.month.values
        C1, V1, sd, rng = indicators(H, mon)
        tab = hourly_normals(g, H, 2022)
        hr = np.round(H["lh"]).astype(int) % 24
        t = (
            pd.DataFrame(dict(m=mon[whole], h=hr[whole], r=rng[whole]))
            .pivot_table(index="m", columns="h", values="r", aggfunc="mean")
            .reindex(index=range(1, 13), columns=range(24))
        )
        tab["rng"] = (
            t.interpolate(axis=1, limit_direction="both").interpolate(axis=0, limit_direction="both").values
        )
        sd = (
            np.nanstd(versus_hour(H["dep"], hr, mon)[~y23]),
            np.nanstd(versus_hour(H["T"], hr, mon)[~y23]),
            np.nanstd(versus_hour(rng, hr, mon)[whole]),
        )
        C1, V1, _, _ = indicators(H, mon, None, sd)
        C2, V2, _, _ = indicators(H, mon, tab, sd)
        L, X, G, C, V = sel(L1, L2), sel(X1, X2), sel(H["G"], H2["G"]), sel(C1, C2), sel(V1, V2)
        F = sel(channels(g, H, X1), channels(g, H2, X2, tab))
        k = g.index.hour.values % STEP == 0
        B, XF = describe(C, X, F, k)
        y, gz, y24, g24 = rain(o)
        q["n12"], q["k12"] = agree(y, gz)
        q["n24"], q["k24"] = agree(y24, g24)
        m = g[~y23]
        mo = m["T"].groupby(m.index.month).mean()
        dr = m["T"].resample("D").agg(lambda s: s.max() - s.min())
        rh = H["RH"][~y23]
        uu, vv = X1[~y23][:, 13], X1[~y23][:, 14]
        cl = np.array(
            [
                lat,
                lon,
                elev / 1000,
                m["T"].mean(),
                mo.max() - mo.min(),
                dr.mean(),
                np.nanmean(rh),
                np.nanstd(rh),
                m.P.std(),
                m.P.diff(3).std(),
                m.ws.mean(),
                np.nanmean(uu),
                np.nanmean(vv),
                m.cc.mean(),
                m.Td.mean(),
                abs(lat),
            ],
            np.float32,
        )
        return (
            i,
            q,
            dict(
                L=L[k].astype(np.int8),
                X=XF,
                G=G[k].astype(np.float32),
                B=B,
                V=V[k],
                y=y[k],
                gz=gz[k],
                cl=cl,
                F=F,
                wet=np.where(o.nrep.values > 0, np.nan_to_num(o.wet.values), np.nan).astype(np.float32),
                hourly=g[["T", "Td", "P", "ws", "wd", "cc", "ce"]].values.astype(np.float32),
                aux=dict(nm=nm, tab=tab, sd=sd),
            ),
        )
    except Exception as e:
        return i, {"err": repr(e)[:100]}, None


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    if not os.path.exists(LIST):
        sys.exit("config/stations.csv is missing.  Run src/prepare_stations.py first.")
    A = pd.read_csv(LIST).drop_duplicates("id").set_index("id")
    A = A[[os.path.exists(f"{CACHE}/hourly/{i}.parquet") for i in A.index]]
    with Pool(2) as p:
        R = p.map(one, [(i, r.LAT, r.LON, r.elev) for i, r in A.iterrows()], chunksize=4)
    rec, keep = [], {}
    # other horizons use the stations that were chosen with the window of 12 h
    chosen = None if HZ == 12 else set(np.load(CACHE + "/views.npz", allow_pickle=True)["ids"].astype(str))
    for i, q, d in R:
        q = dict(q, id=i)
        if d is not None:
            h = len(d["y"]) // 2
            q["wet"] = float(np.nanmean(d["y"]))
            q["pos"] = int(np.nansum(d["y"][h:]))
            q["kappa"] = np.nanmax(
                [q["k12"] if q["n12"] >= 200 else np.nan, q["k24"] if q["n24"] >= 100 else np.nan, -1]
            )
            q["ok"] = (
                q["kappa"] >= 0.5
                and q["pos"] >= 60
                and 0.02 < q["wet"] < 0.75
                and np.isfinite(d["y"]).mean() > 0.85
                if chosen is None
                else i in chosen
            )
            if q["ok"]:
                keep[i] = d
        rec.append(q)
    Q = pd.DataFrame(rec).set_index("id")
    A = A.join(Q)
    A.to_csv(OUT + "/quality.csv")
    ids = [i for i in A.index if i in keep]
    B = A.loc[ids]
    S = lambda k: np.stack([keep[i][k] for i in ids])
    os.makedirs(OUT, exist_ok=True)
    np.savez(
        OUT + "/views.npz",
        L=S("L"),
        V=S("V"),
        y=S("y"),
        gz=S("gz"),
        cl=S("cl"),
        ids=np.array(ids),
        names=B["name"].values.astype(str),
        pool=B.pool.values.astype(str),
        ctry=B.CTRY.values.astype(str),
    )
    HZ == 12 and np.save(CACHE + "/hourly_state.npy", S("hourly"))
    [np.save(f"{OUT}/{c}.npy", S(c)) for c in "XGB"]
    HZ == 12 and (
        pd.to_pickle({i: keep[i]["aux"] for i in ids}, CACHE + "/aux.pkl"),
        np.save(CACHE + "/channels.npy", S("F")),
        np.save(CACHE + "/wet_hourly.npy", S("wet")),
    )
    print(len(A), "candidates,", len(ids), "kept")
    if LIST.endswith("stations.csv") and (lost := set(pd.read_csv(LIST).id) - set(ids)):
        print(f"WARNING: {len(lost)} stations of the article were left out:", *sorted(lost), file=sys.stderr)
    print(B.pool.value_counts().to_dict())
    print(S("L").shape, S("X").shape, S("B").shape, "wet", np.nanmean(S("y")).round(3))
