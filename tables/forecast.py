"""Combination of the warnings with the Global Forecast System for the first selection of three gauge stations: Tables S-XXIII and S-XXIV."""

from common import *
from conditions import climatology

P = np.load(RES + "/sky_full_K3_r0_pred.npz")
C = np.load(RES + "/calib_K3_r0.npz")
FIT = C["target"]  # the 91 development stations that are not gauge stations
OURS = C["z"][:, YEAR23], P["full"].astype(float)
LGBM = C["lgbm"][:, YEAR23], P["LightGBM"].astype(float)
JULY = (int(np.datetime64("2023-07-01T00", "h").astype(int)) - START) // 3
FIRST = YEAR23.start


def forecast(age):
    """Rain of the 12 h after each warning in the last forecast: [time, (interpolated, maximum), station] and the steps of 3 h."""
    g = np.load(f"{RES}/gfs_{age}.npz")
    x, t = np.maximum(g["X"], 0), (g["time"] - START) // 3
    ok = np.isfinite(x).all((1, 2)) & (t >= FIRST) & (t < YEAR23.stop)
    return x[ok], t[ok]


def inputs(x, i):
    lg = lambda a: np.log(a + 0.05)
    a, b = x[:, 0, i], x[:, 1, i]
    return np.stack([(lg(a) + 1.5) / 1.5, (lg(b) + 1) / 1.5, (a > 0.1).astype(float)], 1)


def combine(x, t, extra=None, train=slice(None), test=slice(None)):
    """AUROC and AP of the regression at the test stations.  extra: further inputs of the development and the test stations, [station, step(, input)]."""

    def features(k, i, j, s):
        f = inputs(x[s], i)
        return f if extra is None else np.c_[f, extra[k][j, t[s] - FIRST]]

    F = np.concatenate([features(0, i, j, train) for j, i in enumerate(FIT)]).astype(float)
    b = np.concatenate([Y[i, t[train]] for i in FIT]).astype(float)
    f = np.isfinite(b) & np.isfinite(F).all(1)
    w = blr(F[f], b[f], np.zeros(F.shape[1]), 1.0, 30)
    return 100 * np.array(
        [score(Y[i, t[test]], features(1, i, j, test) @ w[:-1] + w[-1]) for j, i in enumerate(TEST)]
    )


def alone(z, t):
    return 100 * np.array([score(Y[i, t], z[j, t - FIRST]) for j, i in enumerate(TEST)])


def ages():
    t, scores = {}, []
    days = (0, 1, 2, 3, 5, 7)
    for d in days:
        x, s = forecast(d)
        a, b, own = combine(x, s)[:, 0], combine(x, s, OURS)[:, 0], alone(OURS[1], s)[:, 0]
        other = [alone(z, s)[:, 0] for z in (LGBM[1], P["Forecast_+_detect"].astype(float))]
        scores.append([a, b, own, *other])
        early, late = np.where(s < JULY - 4)[0], np.where(s >= JULY)[0]
        c, e = combine(x, s, None, early, late)[:, 0], combine(x, s, OURS, early, late)[:, 0]
        same = combine(x, s, OURS, late, late)[:, 0] - combine(x, s, None, late, late)[:, 0]
        t[d] = {
            "times": len(s),
            "GFS": a.mean(),
            "GFS and PETRICHOR": b.mean(),
            "PETRICHOR": own.mean(),
            "Forecast + detect": other[1].mean(),
            "LightGBM": other[0].mean(),
            "Gain": (b - a).mean(),
            "Lower": interval(b - a)[0],
            "Upper": interval(b - a)[1],
            "Stations with gain": (b > a).sum(),
            "Stations with better warning": (own > a).sum(),
            "January to June -> July to November: GFS": c.mean(),
            "with PETRICHOR": e.mean(),
            "PETRICHOR alone": alone(OURS[1], s[late])[:, 0].mean(),
            "gain": (e - c).mean(),
            "lower": interval(e - c)[0],
            "upper": interval(e - c)[1],
            "stations with gain": (e > c).sum(),
            "gain with weights from July to November": same.mean(),
        }
    t = pd.DataFrame(t)
    save(t, "tableS23_ages")
    cross = lambda a, b: np.interp(-t.loc[b].mean(), -t.loc[a], days).round(1)
    print(
        "days after which the warning is more accurate:",
        cross("GFS", "PETRICHOR"),
        "and",
        cross("January to June -> July to November: GFS", "PETRICHOR alone"),
    )
    np.savez(OUT + "/tables/fig8_ages.npz", days=np.array(days), scores=np.array(scores))


def additions():
    X = np.load(WORK + "/X.npy", mmap_mode="r")
    c = tuple(logit(climatology(Y, s)) for s in (FIT, TEST))
    raw = [
        np.stack([np.nan_to_num(np.array(X[i, YEAR23, :26])) for i in s]).astype(float) for s in (FIT, TEST)
    ]
    mu, sd = raw[0].mean((0, 1)), raw[0].std((0, 1)) + 1e-6
    raw = tuple(np.clip((a - mu) / sd, -5, 5) for a in raw)
    t = {}
    for name, extra in (
        ("GFS", None),
        ("GFS and climatology", c),
        ("GFS and LightGBM", LGBM),
        ("GFS and instrument features", raw),
        ("GFS and PETRICHOR", OURS),
        ("PETRICHOR", "ours"),
        ("LightGBM", "lgbm"),
    ):
        s = {}
        for d in (0, 3):
            x, k = forecast(d)
            s[d] = (
                alone(OURS[1] if extra == "ours" else LGBM[1], k)
                if isinstance(extra, str)
                else combine(x, k, extra)
            )
        t[name] = {
            "AUROC": np.nanmean(s[0][:, 0]),
            "AP": np.nanmean(s[0][:, 1]),
            **{z: np.nanmean(s[0][ZONE[TEST] == q, 0]) for q, z in enumerate(ZONES)},
            "Three days old": np.nanmean(s[3][:, 0]),
        }
    save(pd.DataFrame(t).T, "tableS24_additions")


if __name__ == "__main__":
    ages()
    additions()
