"""Simulated sensor faults, sticking humidity sensors and sprinkler irrigation, with models trained on intact readings and on copies with random faults.
Arguments: basic|sky copies|train|eval|evalb|effect  (evalb: sticking humidity sensor; copies and train are needed for basic only;
effect: mean cooling and decrease of the vapor pressure deficit by the simulated sprinklers)
"""

import sys, pickle, time

kit, stage = sys.argv[1], sys.argv[2]
sys.argv[1] = "3"
from petri import *
from multiprocessing import Pool
from build import compile_votes, indicators, channels, describe, STEP, wetbulb
import baselines as bl, nets, torch
from adages import XNAMES
from faults import spoil

sky = kit == "sky"
v = np.load(CACHE + "/views.npz", allow_pickle=True)
ids, cl, Y = v["ids"], v["cl"], v["y"]
S0 = len(ids)
Hs = np.load(CACHE + "/hourly_state.npy", mmap_mode="r")
aux = pd.read_pickle(CACHE + "/aux.pkl")
IX = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="h")
y23 = np.asarray(IX.year == 2023)
h, te, NH = ARCHIVE, SCORED, 2920
CL = indices(cl, sky)  # indices of the climate distance
A = np.where(np.load(CACHE + "/dev.npy"))[0]
WET = np.load(CACHE + "/wet_hourly.npy", mmap_mode="r")
xi = np.arange(len(XFN)) if sky else NOSKY_X
gi = np.arange(41) if sky else NOSKY_G
bi, bc = (BI, BC) if sky else (NOSKY_B, NOSKY_BC)
nb = int((xi < 26).sum())
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
LIST = (
    [("none", ()), ("sticking humidity sensor", (8,))]
    if stage == "evalb"
    else (
        [("none", ()), ("irrigation", (7,))]
        if sky
        else [
            ("none", ()),
            ("sun-heated shield", (1,)),
            ("damp sensor drift", (2,)),
            ("rough readings", (3,)),
            ("hours lost", (5,)),
            ("all together", (1, 2, 3, 4, 5)),
            ("irrigation", (7,)),
        ]
    )
)
METH = ["LightGBM", "Forecast + detect", "first day", "full", "local rain record"]
OF = f"{CACHE}/fault_copies_{kit}.npz"
OM = f"{CACHE}/res/faults_training_{kit}_models.pkl"


def irrigate(g, i, lh):
    """Sprinklers run from 9 to 13 h local time on every third day in months warmer than 10 deg C if it has not rained for 48 h: the air loses half of its wet-bulb depression at constant wet-bulb temperature, and the effect fades within three hours."""
    g = g.copy()
    T, Td = g["T"].values.copy(), g.Td.values.copy()
    es = lambda t: 6.112 * np.exp(17.625 * t / (243.04 + t))
    RH = np.clip(100 * es(Td) / es(T), 2, 100)
    Tw = wetbulb(T, RH)
    wet = np.nan_to_num(np.array(WET[i], float))
    c = np.r_[0, np.cumsum(wet)]
    n = len(g)
    dry = c[np.arange(n)] - c[np.maximum(np.arange(n) - 48, 0)] == 0
    warm = g["T"].groupby([g.index.year, g.index.month]).transform("mean").values > 10
    day = np.floor((np.arange(n) + (lh[0] - 0)) / 24).astype(int)
    d0 = (
        pd.Series(np.where((lh >= 9) & (lh < 10), dry & warm, np.nan))
        .groupby(day)
        .transform("max")
        .fillna(0)
        .values.astype(bool)
    )
    on = d0 & (day % 3 == 0)
    s = np.zeros(n)
    for a, b, x in ((9, 10, 0.6), (10, 13, 1.0), (13, 14, 0.66), (14, 15, 0.33)):
        s[on & (lh >= a) & (lh < b)] = x
    f = 0.5 * s
    T2 = T - f * np.maximum(T - Tw, 0)
    e2 = es(Tw) - 0.00066 * 1013 * (T2 - Tw)
    e0 = es(Td)
    e2 = np.maximum(e2, e0)
    q = np.log(np.maximum(e2, 0.05) / 6.112)
    m = s > 0
    g.loc[m, "T"] = T2[m]
    g.loc[m, "Td"] = np.minimum(243.04 * q / (17.625 - q), T2)[m]
    return g, float(m.mean())


def stick(g, i):
    """A humidity sensor that has been near saturation (at least 95 %) for three hours keeps reading at least 97 % for the next six hours and returns to the true value within another six hours."""
    g = g.copy()
    T, Td = g["T"].values.copy(), g.Td.values.copy()
    es = lambda t: np.exp(17.625 * t / (243.04 + t))
    RH = np.clip(100 * es(Td) / es(T), 2, 100)
    w = pd.Series((np.nan_to_num(RH) >= 95).astype(float)).rolling(3).sum().values >= 3
    n = len(g)
    q = RH.copy()
    last = -(10**6)
    for k in range(n):
        if w[k]:
            last = k
        a = k - last
        if 0 < a <= 6:
            q[k] = max(RH[k], 97.0)
        elif 6 < a <= 12:
            q[k] = max(RH[k], 97.0 - (97.0 - RH[k]) * (a - 6) / 6)
    z = np.log(q / 100) + 17.625 * T / (243.04 + T)
    m = q > RH + 0.1
    g.loc[m, "Td"] = np.minimum(243.04 * z / (17.625 - z), T)[m]
    return g, float(m.mean())


def feats(g, i):
    lat, lon = float(cl[i, 0]), float(cl[i, 1])
    a = aux[ids[i]]
    mon = IX.month.values
    _, X1, H1 = compile_votes(g, lat, lon)
    _, X2, H2 = compile_votes(g, lat, lon, a["nm"])
    S = lambda u, w: np.where(y23[:, None], w, u)
    C1, _, _, _ = indicators(H1, mon, None, a["sd"])
    C2, _, _, _ = indicators(H1, mon, a["tab"], a["sd"])
    F = S(channels(g, H1, X1), channels(g, H2, X2, a["tab"]))
    kk = IX.hour.values % STEP == 0
    B, XF = describe(S(C1, C2), S(X1, X2), F, kk)
    return B, XF, S(H1["G"], H2["G"])[kk].astype(np.float32), F


def raw(i):
    return pd.DataFrame(np.array(Hs[i]), columns=["T", "Td", "P", "ws", "wd", "cc", "ce"], index=IX).astype(
        float
    )


def broken(i):
    r = np.random.default_rng(7700 + i)
    lh = (IX.hour.values + float(cl[i, 1]) / 15) % 24
    g = raw(i)
    [
        g := spoil(g, q, np.random.default_rng(9000 * q + i), lh)
        for q in ((1, 2, 3, 4, 5) if not sky else (1, 2, 3, 4, 5, 6))
        if r.random() < 0.5
    ]
    return g


def copy(i):
    import threadpoolctl

    with threadpoolctl.threadpool_limits(1):
        B, XF, G, _ = feats(broken(i), i)
        return B[:NH], XF[:NH], G[:NH]


if stage == "effect" and __name__ == "__main__":
    es = lambda t: 0.6112 * np.exp(17.625 * t / (243.04 + t))  # kPa
    deficit = lambda g: es(g["T"].values) - es(g.Td.values)
    test = np.where(~np.load(CACHE + "/dev.npy"))[0]
    R = np.full((len(test), 2), np.nan)
    for j, i in enumerate(test):
        lh = (IX.hour.values + float(cl[i, 1]) / 15) % 24
        a = raw(i)
        b, _ = irrigate(a, i, lh)
        cooler = a["T"].values - b["T"].values
        on = (cooler > 0) & (lh >= 10) & (lh < 13)  # hours with the full effect
        if on.any():
            R[j] = cooler[on].mean(), np.nanmean((deficit(a) - deficit(b))[on])
    print("mean cooling (deg C) and decrease of the vapor pressure deficit (kPa) from 10 to 13 h")
    print("every fourth test station:", np.nanmean(R[::4], 0).round(2))
    print("all test stations:", np.nanmean(R, 0).round(2))
    sys.exit()
if stage == "copies" and __name__ == "__main__":
    t0 = time.time()
    with Pool(nj) as pool:
        R = pool.map(copy, range(S0), chunksize=4)
    np.savez(OF, B=np.stack([r[0] for r in R]), X=np.stack([r[1] for r in R]), G=np.stack([r[2] for r in R]))
    print("copies", round(time.time() - t0), "DONE")
    sys.exit()
if stage == "train" and __name__ == "__main__":
    t0 = time.time()
    m = pickle.load(open(f"{CACHE}/res/{kit}_full_K3_r0_model.pkl", "rb"))
    target, g3 = m["kept"]["target"], m["g"]
    z = np.load(OF)
    cut = lambda f, k: np.concatenate([np.array(np.load(f"{CACHE}/{f}.npy", mmap_mode="r")[:, :NH]), z[k]])
    D = object.__new__(Data)
    D.B, D.X, D.G = cut("B", "B"), cut("X", "X"), cut("G", "G")
    D.cl = np.r_[cl, cl]
    D.S, D.T, D.J = 2 * S0, NH, 41
    D.y = np.concatenate([Y[:, :NH], Y[:, :NH]])
    D.hist, D.test = h, h
    print("data", round(time.time() - t0), flush=True)
    em_ = pd.read_pickle(f"{CACHE}/res/agree_{'sky' if sky else 'basic'}_{len(bi)}_12_94.pkl")[0]

    class R2(Petrichor):
        def agreement(s):
            Q = np.full((D.S, D.T), np.nan, np.float32)
            Q[A, h] = em_
            Q[A + S0, h] = em_
            a = np.r_[A, A + S0]
            s.em = em_
            return s._train(s.bi, a, Q, 200, 0), s._train(s.bc, a, Q, 200, 1)

    p = R2(D, sky=sky, seed=0, pool=A, nj=nj)
    p.mu, p.sd = m["mu"], m["sd"]
    X = D.X[:, :, p.xi[p.xi < 26]]
    p.Z = np.nan_to_num(np.clip((X - p.mu) / p.sd, -5, 5)).astype(np.float32)
    g = np.r_[g3, g3 + S0]
    p.read(g, D.y, a=0.25, need=np.r_[target, target + S0])
    print(
        "detector",
        np.nanmean([score(D.y[i, h], p.q[i, h]) for i in target], 0).round(4),
        np.nanmean([score(D.y[i, h], p.q[i + S0, h]) for i in target], 0).round(4),
        round(time.time() - t0),
        flush=True,
    )
    p.q[S0:] = p.q[:S0]  # a faulty copy keeps the label of its intact original
    r = np.random.default_rng(1000)
    fo = r.permutation(len(target)) % 3
    kept = dict(target=target, fold=fo, model=[], pas=[])
    for f in range(3):
        net = target[fo != f]
        mm, _ = p.network(np.r_[net, net + S0])
        kept["model"].append(mm)
        kept["pas"].append(p.climate_prior(net, r))
        print("fold", f, round(time.time() - t0), flush=True)
    fl = lambda U, ix: U[ix][:, h].reshape(-1, U.shape[2])
    z1 = boost(fl(D.X[:, :, xi], g), D.y[g][:, h].reshape(-1), 0, **small(3))
    H2 = np.stack([np.array(Hs[i], float) for i in g3] + [broken(i).values.astype(float) for i in g3])
    if not sky:
        H2[:, :, 5] = 0
        H2[:, :, 6] = 7600
    AA = bl.air(H2)[:, :NH]
    ex = D.X[g][:, :, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]
    RA1 = boost(
        np.concatenate([AA[:, h], ex[:, h]], 2).reshape(-1, 76), D.y[g][:, h].reshape(-1), 0, **small(3)
    )
    pickle.dump(
        dict(models=p.models, kept=kept, mu=p.mu, sd=p.sd, g=g3, bw=p.bw, a=p.a, z0=z1, RA=RA1),
        open(OM, "wb"),
    )
    print("trained", round(time.time() - t0), "DONE")
    sys.exit()


def bare(m):
    p = object.__new__(Petrichor)
    p.models, p.mu, p.sd, p.bw, p.bi, p.bc, p.xi, p.gi, p.say, p.past = (
        m["models"],
        m["mu"],
        m["sd"],
        m["bw"],
        bi,
        bc,
        xi,
        gi,
        True,
        True,
    )
    return p


class D0:
    pass


def one(j):
    import threadpoolctl

    torch.set_num_threads(1)
    i = target[j]
    f = SETS[0][0]["kept"]["fold"][j]
    g0 = raw(i)
    out = np.zeros((len(SETS), len(LIST), len(METH), 2))
    lh = (IX.hour.values + float(cl[i, 1]) / 15) % 24
    ch = [k for k in range(21) if sky or k not in (11, 12)]
    y = Y[i]
    share = 0.0
    with threadpoolctl.threadpool_limits(1):
        for k, (_, fs) in enumerate(LIST):
            g = g0
            for q in fs:
                if q == 7:
                    g, share = irrigate(g, i, lh)
                elif q == 8:
                    g, share = stick(g, i)
                else:
                    g = spoil(g, q, np.random.default_rng(1000 * q + i), lh)
            B, XF, G, F = feats(g, i)
            net, mu, sd = AIR
            with torch.no_grad():
                Ah = (
                    net(torch.tensor(np.ascontiguousarray(F[8520:, ch].T))[None])[:, :, ::3]
                    .transpose(1, 2)
                    .numpy()[0]
                    * sd
                    + mu
                )
            ex = XF[2840 : 2840 + len(Ah)][:, [XNAMES.index(q) for q in ("T", "sinh", "cosh", "season")]]
            ax = np.concatenate([Ah, ex], 1).astype(np.float32)
            for s, (m, p) in enumerate(SETS):
                M = p.memory(B)
                b = logit(
                    m["kept"]["model"][f].predict(np.concatenate([XF[:, xi], G[:, gi], M], 1), num_threads=1)
                )
                FF = p.basis_of(b, XF, G, M)
                m0, lam = p.start(m["kept"]["pas"][f], CL[i])
                lab = p.date(B[h])
                P = {"LightGBM": logit(m["z0"].predict(XF[:, xi], num_threads=1)), "first day": FF @ m0}
                for nm, t in (("full", lab), ("local rain record", y[h])):
                    w = p.update(FF[h], t, m0, lam)
                    P[nm] = FF @ w[:-1] + w[-1]
                o = np.full(len(y), np.nan)
                o[2840 : 2840 + len(Ah)] = logit(m["RA"].predict(ax, num_threads=1))
                P["Forecast + detect"] = o
                out[s, k] = [score(y[te], P[q][te]) for q in METH]
    return out, share


if stage in ("eval", "evalb") and __name__ == "__main__":
    t0 = time.time()
    m = pickle.load(open(f"{CACHE}/res/{kit}_full_K3_r0_model.pkl", "rb"))
    target, g3 = m["kept"]["target"], m["g"]
    torch.set_num_threads(nj)
    ix = np.r_[g3, target]
    Hh = np.array(Hs[ix])
    if not sky:
        Hh[:, :, 5] = 0
        Hh[:, :, 6] = 7600
    AA = bl.air(Hh)
    src = np.arange(3, len(ix))
    mu, sd = np.nanmean(AA[src][:, 240:2912], (0, 1)), np.nanstd(AA[src][:, 240:2912], (0, 1)) + 1e-6
    X_ = np.load(CACHE + "/X.npy", mmap_mode="r")
    Xg = np.array(X_[g3][:, h])
    ex = Xg[:, :, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]
    yg = Y[g3][:, h].reshape(-1)
    m["RA"] = boost(np.concatenate([AA[:3, h], ex], 2).reshape(-1, 76), yg, 0, **small(3))
    m["z0"] = boost(Xg[:, :, xi].reshape(-1, len(xi)), yg, 0, **small(3))
    del AA, Hh
    net = nets.TCN(21 if sky else 19, 72, c=48)
    net.load_state_dict(torch.load(f"{CACHE}/res/airnet_{kit}.pt"))
    net.eval()
    AIR = (net, mu, sd)
    SETS = [(m, bare(m))]
    if os.path.exists(OM):
        m2 = pickle.load(open(OM, "rb"))
        SETS.append((m2, bare(m2)))
    print("ready", round(time.time() - t0), flush=True)
    with Pool(nj) as pool:
        R = pool.map(one, range(len(target)), chunksize=3)
    sh = np.array([r[1] for r in R])
    R = np.stack([r[0] for r in R])
    np.savez(
        f'{CACHE}/res/{"sticking" if stage == "evalb" else "faults_training"}_{kit}.npz',
        R=R,
        fault=np.array([l[0] for l in LIST]),
        meth=np.array(METH),
        share=sh,
    )
    for s in range(R.shape[1]):
        print(["intact training", "training with faulty copies"][s])
        print(
            pd.DataFrame(np.nanmean(R[:, s, :, :, 0], 0), index=[l[0] for l in LIST], columns=METH)
            .round(4)
            .to_string()
        )
    print("share of irrigated hours", sh.mean().round(3), "DONE", round(time.time() - t0))
