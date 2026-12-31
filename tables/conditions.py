"""Warnings under other conditions, their calibration and their economic value for the first selection of three gauge stations: Tables S-X, S-XII, S-XVI and S-XVII and Fig. 8(c)."""

from common import *
from scipy.stats import rankdata

P = np.load(RES + "/sky_full_K3_r0_pred.npz")
NAMES = {
    k: k.replace("_", " ").replace("Sayings majority", "Sayings, majority")
    for k in P.files
    if k
    not in (
        "q",
        "full",
        "local_rain_record",
        "shared",
        "first_day",
        "no_climate_prior",
        "_detect_in_true_air",
    )
}
Z = {
    SHOWN.get(n, n): P[k].astype(float)
    for k, n in {"full": "full", "local_rain_record": "local rain record", **NAMES}.items()
}
ALTERNATIVES = list(NAMES.values())
OURS, LOCAL = "PETRICHOR", "Local rain record, one year"
y = Y[TEST][:, YEAR23]
known = np.isfinite(y)
before = Y[TEST][:, 2916:5831]  # rain in the 12 h before the warning
totals = V["gz"][TEST][:, YEAR23]
time = pd.date_range("2022-01-01", periods=5840, freq="3h")
month = time.month.values
clock = np.stack(
    [((time.hour.values + CLIMATE[i, 1] / 15) % 24 // 3).astype(int) % 8 for i in range(len(Y))]
)  # eight periods of local time


def climatology(source, stations):
    """Smoothed frequency of rain for each month and time of day in 2022, applied to 2023."""
    out = []
    smooth = (
        lambda m: m
        + 0.5 * (np.roll(m, 1, 0) + np.roll(m, -1, 0))
        + 0.25 * (np.roll(m, 1, 1) + np.roll(m, -1, 1))
    )
    for i in stations:
        e = YEAR22.stop
        a, s, n = source[i, :e], np.zeros((12, 8)), np.zeros((12, 8))
        f = np.isfinite(a)
        np.add.at(s, (month[:e][f] - 1, clock[i, :e][f]), a[f])
        np.add.at(n, (month[:e][f] - 1, clock[i, :e][f]), 1)
        out.append(((smooth(s) + 4 * np.nanmean(a)) / (smooth(n) + 4))[month[YEAR23] - 1, clock[i, YEAR23]])
    return np.stack(out)


def seasons():
    """Table S-X: AUROC for pairs of windows of the same group only."""

    def within(z, group):
        o = np.full(len(y), np.nan)
        for j in range(len(y)):
            f, a, b = known[j] & np.isfinite(z[j]), 0.0, 0.0
            for g in np.unique(group[j]):
                h = f & (group[j] == g)
                rain = y[j][h] == 1
                n1, n0 = rain.sum(), (~rain).sum()
                # pairs with a higher warning for the window with rain, from the rank sum
                a += rankdata(z[j][h])[rain].sum() - n1 * (n1 + 1) / 2
                b += n1 * n0
            o[j] = 100 * a / b if b else np.nan
        return o

    q = P["q"].astype(float)
    base = {
        "Persistence, local rain record": np.where(np.isfinite(before), before, 0.5),
        "Climatology, local rain record": climatology(Y, TEST),
        "Climatology, hindsight labels": climatology(q, TEST),
    }
    m = np.repeat(month[YEAR23][None], len(y), 0)
    h = 10 * m + clock[TEST][:, YEAR23]
    t = {
        n: {
            "Year": np.nanmean(auroc(y, z)),
            "Same month": np.nanmean(within(z, m)),
            "Same month and time": np.nanmean(within(z, h)),
        }
        for n, z in {**Z, **base}.items()
    }
    save(pd.DataFrame(t).T.sort_values("Same month", ascending=False), "tableS10_seasons")


def conditions():
    """Table S-XII."""
    amount = lambda mm: np.where(np.isfinite(totals), (totals >= mm).astype(float), np.nan)
    cases = {
        "All warnings": (y, None),
        "After 12 dry hours": (y, before == 0),
        **{f"Rain of at least {mm} mm": (amount(mm), None) for mm in (1, 5, 10, 20)},
    }
    t = {}
    row = lambda s, best: {
        "Stations": np.isfinite(s[OURS]).sum(),
        "PETRICHOR": np.nanmean(s[OURS]),
        "Best alternative": np.nanmean(s[best]),
        "Name": best,
        "LightGBM": np.nanmean(s["LightGBM"]),
        "Local record": np.nanmean(s[LOCAL]),
        "Gain": np.nanmean(s[OURS] - s[best]),
        **dict(zip(("Lower", "Upper"), interval(s[OURS] - s[best]))),
        "Stations with gain": (s[OURS] > s[best]).sum(),
    }
    for name, (labels, keep) in cases.items():
        s = {n: auroc(labels, z, keep, 20) for n, z in Z.items()}
        t[name] = row(s, max(ALTERNATIVES, key=lambda n: np.nanmean(s[n])))
    r = load("otheryear_K3")[0]["R"]
    s = {SHOWN.get(n, n): 100 * x[:, 0] for n, x in r.items()}
    t["Years exchanged"] = row(s, max((n for n in r if n not in OWN), key=lambda n: np.nanmean(s[n])))
    save(pd.DataFrame(t).T.infer_objects(), "tableS12_conditions")
    first = load("sky_full_K3")[0]["R"]
    print(
        "correlation of the station scores in both years:",
        np.corrcoef(first["full"][:, 0], r["full"][:, 0])[0, 1].round(2),
    )
    print(
        "more accurate than LightGBM in both years:",
        ((first["full"] > first["LightGBM"]) & (r["full"] > r["LightGBM"]))[:, 0].sum(),
    )


def scale(key, year=YEAR22):
    """Factor and shift of the logit from the rain records of 2022 at the development stations that are not gauge stations (mean of three selections)."""
    w = []
    for r in range(3):
        c = np.load(f"{RES}/calib_K3_r{r}.npz")
        a, b = Y[c["target"]][:, year], c[key][:, year]
        f = np.isfinite(a)
        w.append(blr(b[f][:, None].astype(float), a[f].astype(float), np.zeros(1), 1e-3, 30))
    return np.mean(w, 0)


def value(p, ratio):
    """Economic value (%) for each ratio of cost and loss, summed over the stations."""
    o = []
    for c in ratio:
        gain = best = 0.0
        for j in range(len(y)):
            f = known[j] & np.isfinite(p[j])
            s, a = y[j][f].mean(), p[j][f] >= c
            constant = min(c, s)
            gain += constant - (c * a.mean() + (y[j][f] * ~a).mean())
            best += constant - c * s
        o.append(100 * gain / best)
    return np.array(o)


def calibration():
    """Tables S-XVI and S-XVII and Fig. 8(c)."""
    a, b = np.round(scale("z"), 2)
    c, d = np.round(scale("lgbm"), 3)
    print(f"logits: PETRICHOR {a} and {b}, LightGBM {c} and {d}")
    a2, b2 = scale("z", YEAR23)
    error = lambda s, t: ((sig(s * Z[OURS] + t) - y)[known] ** 2).mean()
    print(
        f"with the rain records of 2023: PETRICHOR {a2:.2f} and {b2:.2f},",
        f"change of the Brier score {error(a2, b2) - error(a, b):.4f}",
    )
    p = {OURS: sig(a * Z[OURS] + b), "LightGBM": sig(c * Z["LightGBM"] + d), LOCAL: sig(Z[LOCAL])}
    t = {}
    for k in range(10):
        for n, x in p.items():
            m = known & (x >= k / 10) & (x < (k + 1) / 10 + (k == 9))
            for q, s in (
                ("Windows", m.sum()),
                ("Mean", x[m].mean() if m.sum() >= 100 else np.nan),
                ("Observed", y[m].mean() if m.sum() >= 100 else np.nan),
            ):
                t.setdefault((n, q), []).append(s)
    save(
        pd.DataFrame(t, index=[f"{k / 10:.1f} to {(k + 1) / 10:.1f}" for k in range(10)]),
        "tableS16_calibration",
    )
    # the skill compares sums over the stations, in which each station has the same weight
    station_brier = lambda q: np.nanmean((q - y) ** 2, 1)
    reference = station_brier(climatology(Y, TEST)).sum()
    t = {}
    for n in (OURS, "Forecast + detect", "LightGBM", LOCAL):
        z, hits, false = Z[n], [], []
        for j in range(len(y)):
            w = z[j] > np.nanquantile(z[j], 0.7)
            hits.append((w & (y[j] == 1)).sum() / (y[j] == 1).sum())
            false.append((w & (y[j] == 0)).sum() / (w & known[j]).sum())
        brier = ((p[n] - y)[known] ** 2).mean() if n in p else np.nan
        t[n] = {
            "Brier score": brier,
            "Skill": 100 * (1 - station_brier(p[n]).sum() / reference) if n in p else np.nan,
            "Announced": 100 * np.mean(hits),
            "False": 100 * np.mean(false),
        }
    save(pd.DataFrame(t).T, "tableS17_scores", 3)
    # the logits of Forecast + detect are adjusted with the rain records of the test stations themselves
    z = Z["Forecast + detect"]
    f = known & np.isfinite(z)
    w = blr(z[f][:, None], y[f], np.zeros(1), 1e-3, 30)
    ratio = np.linspace(0.04, 0.8, 60)
    save(
        pd.DataFrame(
            {
                LOCAL: value(p[LOCAL], ratio),
                OURS: value(p[OURS], ratio),
                "Forecast + detect": value(sig(w[0] * z + w[1]), ratio),
            },
            index=ratio.round(4),
        ),
        "fig8c_value",
    )


if __name__ == "__main__":
    seasons()
    conditions()
    calibration()
