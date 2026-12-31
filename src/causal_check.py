"""Two checks of the inputs.  (1) The inputs of the warning do not use the future: the record of a test station is cut at a random hour, all inputs are computed again
from the rest, and the inputs for this hour must not change.  (2) The training does not use readings from the time of the first warning or later: these readings are replaced,
and the features, labels, and votes of the training steps, the climate indices, and the usual values must not change.
"""

from build import *
from petri import Petrichor, BC, small
from core import Data, logit, boost

D = Data()
A = pd.read_csv(LIST).drop_duplicates("id").set_index("id")
aux = pd.read_pickle(CACHE + "/aux.pkl")
r = np.random.default_rng(7)
dev = np.where(np.load(CACHE + "/dev.npy"))[0]
m = boost(
    D.B[dev[:3]][:, D.hist][:, :, BC].reshape(-1, len(BC)), D.y[dev[:3]][:, D.hist].reshape(-1), 1, **small(3)
)
worst = dict(X=0.0, G=0.0, L=0.0, M=0.0)
n = 0
full = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="h")
base_load = load
for i in r.choice(np.where(~np.load(CACHE + "/dev.npy"))[0], 40, replace=False):
    k = D.ids[i]
    lat, lon = A.loc[k, "LAT"], A.loc[k, "LON"]
    o = pd.read_parquet(f"{CACHE}/hourly/{k}.parquet").set_index("time")
    cov = o.notna().mean()
    use = "slp" if cov.slp >= 0.9 or cov.slp >= cov.alt else "alt"
    M = Petrichor.shifts(logit(m.predict(D.B[i][:, BC])))
    for t in r.integers(3200, 5800, 5):
        cut = full[3 * t]
        p = o.copy()
        p.loc[p.index > cut, [c for c in p.columns if c != "id"]] = np.nan
        import build as B_

        real = pd.read_parquet
        other = "alt" if use == "slp" else "slp"
        p[other] = np.nan
        B_.pd.read_parquet = lambda *a, **q: p.reset_index()
        g, _, _ = base_load(k, lat, lon)
        B_.pd.read_parquet = real
        g = g[g.index <= cut]
        a = aux[k]
        L2, X2, H2 = compile_votes(g, lat, lon, a["nm"])
        mon = g.index.month.values
        C2, _, _, _ = indicators(H2, mon, a["tab"], a["sd"])
        F = channels(g, H2, X2, a["tab"])
        kk = g.index.hour.values % 3 == 0
        Bb, XF = describe(C2, X2, F, kk)
        Mt = Petrichor.shifts(logit(m.predict(Bb[:, BC])))
        d = lambda u, v: float(np.nanmax(np.abs(np.nan_to_num(u) - np.nan_to_num(v))))
        for nm, u, v in (
            ("X", XF[-1], D.X[i, t]),
            ("G", H2["G"][kk][-1], D.G[i, t]),
            ("L", L2[kk][-1].astype(float), D.L[i, t].astype(float)),
            ("M", Mt[-1], M[t]),
        ):
            e = d(u, v)
            worst[nm] = max(worst[nm], e)
            if e > 1e-3:
                print(
                    "differs",
                    k,
                    t,
                    nm,
                    round(e, 4),
                    (
                        [XFN[q] for q in np.where(np.abs(np.nan_to_num(u) - np.nan_to_num(v)) > 1e-3)[0]][:6]
                        if nm == "X"
                        else np.where(np.abs(np.nan_to_num(u) - np.nan_to_num(v)) > 1e-3)[0][:6]
                    ),
                )
        n += 1
print("cuts checked", n, "largest change", {k: round(v, 6) for k, v in worst.items()})

import build


def replaced(i, lat, lon):
    """Record of a station with other readings from 0 h UTC on January 1, 2023, on."""
    g, o, q = base_load(i, lat, lon)
    g, o, late = g.copy(), o.copy(), g.index >= pd.Timestamp("2023-01-01")
    r = np.random.default_rng(1)
    for c in g:
        g.loc[late, c] = 0.5 * r.permutation(g.loc[late, c].values) + 3
    o.loc[late, "wet"] = r.permutation(o.loc[late, "wet"].values)
    return g, o, q


def largest(u, v):
    u, v = (np.nan_to_num(np.asarray(a, float), nan=-99) for a in (u, v))
    return float(np.abs(u - v).max())


worst, h = {}, D.hist
for k in D.ids[::12]:
    station = k, A.loc[k, "LAT"], A.loc[k, "LON"], A.loc[k, "elev"]
    build.load = base_load
    u = build.one(station)[2]
    build.load = replaced
    v = build.one(station)[2]
    e = {c: largest(u[c][h], v[c][h]) for c in ("B", "X", "G", "V", "L", "y")}
    e["channels"] = largest(u["F"][: 3 * h.stop], v["F"][: 3 * h.stop])
    e["climate"] = largest(u["cl"], v["cl"])
    e["usual values"] = max(
        [largest(u["aux"]["sd"], v["aux"]["sd"])]
        + [largest(u["aux"]["tab"][c], v["aux"]["tab"][c]) for c in v["aux"]["tab"]]
    )
    worst = {c: max(x, worst.get(c, 0.0)) for c, x in e.items()}
build.load = base_load
last = full[3 * (h.stop - 1)]
print("last training label:", last, "stations", len(D.ids[::12]), "largest change", worst)
