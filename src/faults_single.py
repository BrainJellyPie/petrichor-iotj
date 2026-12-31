"""Simulated sensor faults of the test stations, one at a time and all together, with models trained on intact readings.  Arguments: sky|basic"""

import sys, pickle, time

kit = sys.argv[1]
sys.argv[1] = "3"
from petri import *
from multiprocessing import Pool
from build import compile_votes, indicators, channels, describe, STEP, versus_hour
import baselines as bl, nets, torch
from adages import XNAMES
from faults import spoil

sky = kit == "sky"
v = np.load(CACHE + "/views.npz", allow_pickle=True)
ids, cl, Y = v["ids"], v["cl"], v["y"]
Hs = np.load(CACHE + "/hourly_state.npy", mmap_mode="r")
aux = pd.read_pickle(CACHE + "/aux.pkl")
IX = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="h")
y23 = np.asarray(IX.year == 2023)
m = pickle.load(open(f"{CACHE}/res/{kit}_full_K3_r0_model.pkl", "rb"))
target = m["kept"]["target"]
h, te = ARCHIVE, SCORED
CL = indices(cl, sky)  # indices of the climate distance
g3 = m["g"]
p = object.__new__(Petrichor)
xi = np.arange(len(XFN)) if sky else NOSKY_X
gi = np.arange(41) if sky else NOSKY_G
p.models, p.mu, p.sd, p.bw, p.bi, p.bc, p.xi, p.gi, p.say, p.past = (
    m["models"],
    m["mu"],
    m["sd"],
    m["bw"],
    BI if sky else NOSKY_B,
    BC if sky else NOSKY_BC,
    xi,
    gi,
    True,
    True,
)
X_ = np.load(CACHE + "/X.npy", mmap_mode="r")
z0 = boost(np.array(X_[g3][:, h])[:, :, xi].reshape(-1, len(xi)), Y[g3][:, h].reshape(-1), 0, **small(3))
nb = int((xi < 26).sum())
LIST = (
    [
        ("none", ()),
        ("sun-heated shield", (1,)),
        ("damp sensor drift", (2,)),
        ("rough readings", (3,)),
        ("vane turned", (4,)),
        ("hours lost", (5,)),
        ("coarse cloud", (6,)),
        ("all together", (1, 2, 3, 4, 5, 6)),
    ]
    if sky
    else [("none", ()), ("all together", (1, 2, 3, 4, 5))]
)
METH = ["LightGBM", "self-training", "first day", "full", "local rain record", "Forecast + detect"]


class D0:
    pass


def air_model():
    torch.set_num_threads(2)
    f = f"{CACHE}/res/airnet_{kit}.pt"
    ix = np.r_[g3, target]
    Hh = np.array(Hs[ix])
    if not sky:
        Hh[:, :, 5] = 0
        Hh[:, :, 6] = 7600
    F = np.load(CACHE + "/channels.npy", mmap_mode="r")[ix]
    wet = np.load(CACHE + "/wet_hourly.npy")[ix]
    sq = bl.Seq(D0(), F, wet, sky, 0)
    A = bl.air(Hh)
    ex = np.stack(
        [np.array(X_[i][:, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]) for i in ix]
    )
    RA = boost(
        np.concatenate([A[:3, h], ex[:3, h]], 2).reshape(-1, 76), Y[g3][:, h].reshape(-1), 0, **small(3)
    )
    net, mu, sd = bl.forecaster(sq, A, np.arange(3, len(ix)))
    torch.save(net.state_dict(), f)
    return RA, net, mu, sd, sq.n


def one(j):
    import threadpoolctl

    torch.set_num_threads(1)
    i = target[j]
    lat, lon = float(cl[i, 0]), float(cl[i, 1])
    a = aux[ids[i]]
    f = m["kept"]["fold"][j]
    g0 = pd.DataFrame(np.array(Hs[i]), columns=["T", "Td", "P", "ws", "wd", "cc", "ce"], index=IX).astype(
        float
    )
    out = np.zeros((len(LIST), len(METH), 2))
    lh = (IX.hour.values + lon / 15) % 24
    mon = IX.month.values
    ch = [k for k in range(21) if sky or k not in (11, 12)]
    with threadpoolctl.threadpool_limits(1):
        for k, (_, fs) in enumerate(LIST):
            g = g0
            for q in fs:
                g = spoil(g, q, np.random.default_rng(1000 * q + i), lh)
            _, X1, H1 = compile_votes(g, lat, lon)
            _, X2, H2 = compile_votes(g, lat, lon, a["nm"])
            S = lambda u, w: np.where(y23[:, None], w, u)
            C1, _, _, _ = indicators(H1, mon, None, a["sd"])
            C2, _, _, _ = indicators(H1, mon, a["tab"], a["sd"])
            F = S(channels(g, H1, X1), channels(g, H2, X2, a["tab"]))
            kk = IX.hour.values % STEP == 0
            B, XF = describe(S(C1, C2), S(X1, X2), F, kk)
            G = S(H1["G"], H2["G"])[kk].astype(np.float32)
            y = Y[i]
            M = p.memory(B)
            b = logit(
                m["kept"]["model"][f].predict(np.concatenate([XF[:, xi], G[:, gi], M], 1), num_threads=1)
            )
            FF = p.basis_of(b, XF, G, M)
            m0, lam = p.start(m["kept"]["pas"][f], CL[i])
            lab = p.date(B[h])
            zb = logit(z0.predict(XF[:, xi], num_threads=1))
            R = np.c_[zb, FF[:, 1 : 1 + nb]]
            ws = p.update(R[h], sig(1.5 * zb[h]), np.r_[1.0, np.zeros(nb)], np.r_[5.0, np.full(nb, 30.0)])
            P = {"LightGBM": zb, "first day": FF @ m0, "self-training": R @ ws[:-1]}
            for nm, t in (("full", lab), ("local rain record", y[h])):
                w = p.update(FF[h], t, m0, lam)
                P[nm] = FF @ w[:-1] + w[-1]
            RA, net, mu, sd, n = AIR
            with torch.no_grad():
                Ah = (
                    net(torch.tensor(np.ascontiguousarray(F[8520:, ch].T))[None])[:, :, ::3]
                    .transpose(1, 2)
                    .numpy()[0]
                    * sd
                    + mu
                )
            ex = XF[2840 : 2840 + len(Ah)][:, [XNAMES.index(q) for q in ("T", "sinh", "cosh", "season")]]
            o = np.full(len(y), np.nan)
            o[2840 : 2840 + len(Ah)] = logit(
                RA.predict(np.concatenate([Ah, ex], 1).astype(np.float32), num_threads=1)
            )
            P["Forecast + detect"] = o
            out[k] = [score(y[te], P[q][te]) for q in METH]
    return out


if __name__ == "__main__":
    t0 = time.time()
    AIR = air_model()
    print("air model", round(time.time() - t0), flush=True)
    with Pool(int(os.environ.get("OMP_NUM_THREADS", 2))) as pool:
        R = np.stack(pool.map(one, range(len(target)), chunksize=3))
    np.savez(
        f"{CACHE}/res/faults_single_{kit}.npz", R=R, fault=np.array([l[0] for l in LIST]), meth=np.array(METH)
    )
    print(
        pd.DataFrame(np.nanmean(R[..., 0], 0), index=[l[0] for l in LIST], columns=METH).round(4).to_string(),
        "DONE",
        round(time.time() - t0),
    )
