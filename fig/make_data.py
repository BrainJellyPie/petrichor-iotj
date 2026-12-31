"""Collect the data of all figures from the results of the experiments and from the tables: results/figures/fig_data.npz.
The coastlines are the 1:110m land polygons of Natural Earth from the package world-atlas."""

import io, json, os, sys, tarfile, urllib.request, numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables"))
from common import *
from adages import KEYS, LABEL

D = {}
table = lambda name, **k: pd.read_csv(f"{OUT}/tables/{name}.csv", index_col=0, **k)
quote = lambda s: s.replace("'", "\u2019")


def coastlines():
    f = WORK + "/fig/land-110m.json"
    if not os.path.exists(f):
        os.makedirs(WORK + "/fig", exist_ok=True)
        meta = json.loads(
            urllib.request.urlopen("https://registry.npmjs.org/world-atlas/latest", timeout=60).read()
        )
        b = urllib.request.urlopen(meta["dist"]["tarball"], timeout=60).read()
        open(f, "wb").write(tarfile.open(fileobj=io.BytesIO(b)).extractfile("package/land-110m.json").read())
    t = json.load(open(f))
    arcs = [
        np.cumsum(np.array(a), 0) * t["transform"]["scale"] + t["transform"]["translate"] for a in t["arcs"]
    ]
    rings = []
    for g in t["objects"]["land"]["geometries"]:
        for polygon in g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]:
            p = [arcs[i] if i >= 0 else arcs[~i][::-1] for i in polygon[0]]  # outer ring
            rings.append(np.concatenate([p[0]] + [q[1:] for q in p[1:]]))
    D.update(land_xy=np.concatenate(rings), land_n=np.array([len(r) for r in rings]))


def figures_2_and_3():
    o, p, s = (
        np.load(WORK + "/fig/onset.npz"),
        np.load(RES + "/portable.npz"),
        np.load(WORK + "/fig/signs.npz"),
    )
    n, rows = o["N"], []
    for k in (0, 1, 2, 5, 6, 3, 4):
        for z in range(5):
            f = (o["Z"] == z) & (n > 20)
            a = o["S"][f][:, k]
            w = n[f][:, None] * np.isfinite(a)
            rows.append((np.nan_to_num(a) * w).sum(0) / w.sum(0))
    D.update(
        f2_trace=np.array(rows),
        f2_hours=o["rel"],
        f2_onsets=n.sum(),
        f2_detector=p["detector"].mean(0),
        f2_forecaster=p["forecaster"].mean(0),
        f2_distance=p["cd"].ravel(),
        f2_pairs=100 * p["P"].reshape(2, -1),
    )
    D.update(f3_signs=np.stack([s["fall"], s["west"], s["damp"]]), f3_lat=s["lat"], f3_lon=s["lon"])


def figures_4_and_5():
    runs = {K: compared(load(f"sky_full_K{K}")) for K in (0, 1, 2, 3, 5, 10, 30, 94)}
    methods = alternatives(runs[3])
    curves = [
        "full",
        "local rain record",
        "Forecast + detect",
        "Self-training",
        "Future-guided learning",
        "GRU",
        "LightGBM",
    ]
    Ks = [K for K in runs if K]
    m = lambda K, n: np.nanmean(x) if (x := mean(runs[K], n)) is not None else np.nan
    D.update(
        f3_methods=np.array(["ours K=3", "ours K=0"] + methods),
        f3_scores=np.stack(
            [mean(runs[3], "full"), mean(runs[0], "full")] + [mean(runs[3], n) for n in methods]
        ),
    )
    D.update(
        f3_K=np.array(Ks),
        f3_curve_names=np.array(curves),
        f3_curves=np.array([[m(K, n) for K in Ks] for n in curves]),
    )
    d = runs[3][0]
    D.update(
        f4_lon=CLIMATE[TEST, 1],
        f4_lat=CLIMATE[TEST, 0],
        f4_zone=ZONE[TEST],
        f4_gauge_lon=CLIMATE[d["g"], 1],
        f4_gauge_lat=CLIMATE[d["g"], 0],
    )
    D.update(f4_ours=100 * d["R"]["full"][:, 0], f4_base=100 * d["R"]["Forecast + detect"][:, 0])


def figure_6():
    e = np.load(RES + "/exchange.npz")
    t = table("tableS9_parts")
    names = {
        "All hindsight labels in training": "All hindsight labels",
        "Local update": "Local update",
        "Hindsight labels in the shared forecaster": "Shared training",
        "Full course of the readings": "Full course of readings",
        "Climate prior, first day": "Climate prior, first day",
        "Agreement of the indicators, K=3": "Indicator agreement",
        "Recent rain": "Recent rain",
    }
    t = t.loc[list(names), ["Change", "Lower", "Upper"]].astype(float).sort_values("Change")
    D.update(
        f5_days=e["N"],
        f5_alone=100 * e["M"],
        f7_parts2=np.array([names[n] for n in t.index]),
        f7_change2=t.values,
    )
    s, runs = load("labelsource_sky_K3"), load("sky_full_K3")
    w = lambda n: 100 * np.mean([d["out"][n]["warning"][:, 0] for d in s.values()], 0)
    own = 100 * np.mean([runs[r]["R"]["Self-training"][:, 0] for r in s], 0)
    D.update(
        f5_source=np.stack(
            [own]
            + [
                w(n)
                for n in (
                    "satellite",
                    "hindsight",
                    "reanalysis",
                    "reanalysis + detector",
                    "satellite + detector",
                )
            ]
        )
    )
    D.update(
        f5_source_names=np.array(
            [
                "own\npredictions",
                "satellite",
                "detector",
                "reanalysis",
                "detector and\nreanalysis",
                "detector and\nsatellite",
            ]
        )
    )
    D["f5_record"] = np.mean([100 * np.nanmean(runs[r]["R"]["local rain record"][:, 0]) for r in s])


def figure_7():
    """Rows: LightGBM, best alternative, PETRICHOR, local rain record."""
    c, h, m = table("tableS12_conditions"), table("tableS14_horizons"), table("table1_auroc")
    col = ["LightGBM", "Best alternative", "PETRICHOR", "Local record"]
    four = {
        n: c.loc[k, col].astype(float).values
        for n, k in {
            "Main setting": "All warnings",
            "After dry hours": "After 12 dry hours",
            "Rain \u2265 10 mm": "Rain of at least 10 mm",
            "Years exchanged": "Years exchanged",
        }.items()
    }
    g = load("sky_full_K3")[0]["G"]
    others = [k for k in g if k not in OWN]
    p = np.load(RES + "/sky_full_K3_r0_pred.npz")["local_rain_record"].astype(float)
    t = V["gz"][TEST][:, YEAR23]
    record = [
        roc_auc_score(t[j][f] >= 0.25, p[j][f])
        for j in range(len(TEST))
        for f in [np.isfinite(t[j])]
        if f.sum() > 200
    ]
    x = {k: 100 * np.nanmean(g[k][:, 0]) for k in others + ["full"]}
    four["Gauge totals"] = [x["LightGBM"], max(x[k] for k in others), x["full"], 100 * np.mean(record)]
    local = "Local rain record, one year"
    rest = [i for i in h.index if i not in ("PETRICHOR", local, "detector")]
    for k in ("6 h", "24 h"):
        four[f"{k} ahead"] = [
            h.loc["LightGBM", k],
            h.loc[rest, k].max(),
            h.loc["PETRICHOR", k],
            h.loc[local, k],
        ]
    k = "no cloud sensor, K=3"
    rest = [i for i in m.index if i not in ("PETRICHOR", local)]
    four["No cloud sensor"] = [
        m.loc["LightGBM", k],
        m.loc[rest, k].max(),
        m.loc["PETRICHOR", k],
        m.loc[local, k],
    ]
    D.update(f6_cond=np.array(list(four.values())).T, f6_cond_names=np.array(list(four)))
    f = pd.read_csv(OUT + "/tables/tableS26_faults.csv", index_col=0, header=[0, 1])["All instruments"].iloc[
        :8
    ]
    a = f[["LightGBM", "Forecast + detect", "PETRICHOR", local]].values.T
    D.update(
        f6_fault=a,
        f6_fault_names=np.array(
            [
                "No fault",
                "Hot shield",
                "Humidity drift",
                "Noisy data",
                "Turned vane",
                "Hours lost",
                "Coarse cloud",
                "All together",
            ]
        ),
    )
    n = table("tableS25_reference_network")
    rest = [
        i
        for i in n.index
        if i not in ("PETRICHOR", local, "detector") and not i.startswith(("Gain", "Lower", "Upper"))
    ]
    D.update(
        f6_crn=np.array([n.loc["LightGBM"], n.loc[rest].max(), n.loc["PETRICHOR"], n.loc[local]], float),
        f6_crn_K=n.columns.astype(int).values,
    )


def figure_8():
    a = np.load(OUT + "/tables/fig8_ages.npz")
    v = table("fig8c_value")
    D.update(
        f7_age=a["days"],
        f7_age_scores=a["scores"],
        f7_ratio=v.index.values.astype(float),
        f7_value=v[["Local rain record, one year", "PETRICHOR", "Forecast + detect"]].values.T,
    )


def supplementary_figures():
    T = np.load(RES + "/trial.npz", allow_pickle=True)
    s, truth = T["detector_K3"], T["rain_record_2023"][TEST]
    order = np.argsort(CLIMATE[:, 0])
    shown = [
        "bright_dark",
        "low_clouds",
        "smoke",
        "salt",
        "doors",
        "ropes",
        "evening_red",
        "fog_rain",
        "glass_low",
        "glass_falls",
        "still",
        "south",
        "east",
        "west",
        "winter_warm",
        "calm_storm",
        "fog_summer",
        "early_dew",
        "no_dew",
        "many_stars",
    ]
    D.update(
        f6_lat=CLIMATE[order, 0],
        f6_support=np.array([100 * s[order, KEYS.index(k)] for k in shown]),
        f6_labels=np.array([quote(LABEL[k]) for k in shown]),
    )
    both = np.isfinite(s[TEST]) & np.isfinite(truth)
    D.update(f6_verdict=100 * s[TEST][both], f6_record=100 * truth[both])

    def correlation(k):
        a = T[k][TEST]
        f = np.isfinite(a) & np.isfinite(truth)
        return np.corrcoef(a[f], truth[f])[0, 1]

    D["f6_corr"] = np.array(
        [
            correlation(k)
            for k in (
                "detector_K3",
                "detector_K0",
                "LightGBM",
                "majority",
                "FlyingSquid",
                "Snorkel",
                "rain_record_2022",
            )
        ]
    )
    # 16 days at two stations: the days whose AUROC and share of rain are closest to those of the whole year
    p = np.load(RES + "/sky_full_K3_r0_pred.npz")["full"].astype(float)
    G, wet = np.load(WORK + "/G.npy", mmap_mode="r"), np.load(WORK + "/wet_hourly.npy", mmap_mode="r")
    a, b = scale_and_shift()
    signs = ["bright_dark", "smoke", "salt", "doors", "ropes", "glass_low", "south", "evening_red"]
    ix, n, first = [KEYS.index(k) for k in signs], 128, YEAR23.start
    argue, warning, rain, label, day = [], [], [], [], []
    for name in ("063750-99999", "429710-99999"):  # Volkel and Bhubaneswar
        j = int(np.where(IDS[TEST] == name)[0][0])
        i, y = TEST[j], Y[TEST[j], first : first + p.shape[1]]
        f = np.isfinite(y)
        year, best = (roc_auc_score(y[f], p[j][f]), y[f].mean()), None
        for s0 in range(0, p.shape[1] - n, 16):
            u = y[s0 : s0 + n]
            if np.isfinite(u).all() and 0.15 < u.mean() < 0.85:
                d = abs(roc_auc_score(u, p[j][s0 : s0 + n]) - year[0]) + 0.7 * abs(u.mean() - year[1])
                best = min(best or (9, 0), (d, s0))
        s0 = best[1]
        argue.append(100 * (np.array(G[i, first + s0 : first + s0 + n])[:, ix] * np.nan_to_num(s[i])[ix]).T)
        warning.append(sig(a * p[j][s0 : s0 + n] + b))
        rain.append(np.array(wet[i, 3 * (first + s0) : 3 * (first + s0 + n)]))
        label.append(Y[i, first + s0 : first + s0 + n])
        start = pd.Timestamp("2022-01-01") + pd.Timedelta(hours=3 * (first + s0))
        day.append(f"{start.day} {start:%B %Y}")
        print(name, start)
    D.update(
        f8_argue=np.stack(argue),
        f8_warning=np.stack(warning),
        f8_wet=np.stack(rain),
        f8_rain12=np.stack(label),
        f8_day=np.array(day),
        f8_labels=np.array([quote(LABEL[k]) for k in signs]),
    )


def scale_and_shift():
    from conditions import scale

    return np.round(scale("z"), 2)


if __name__ == "__main__":
    os.makedirs(OUT + "/figures", exist_ok=True)
    D["ctry"] = np.unique(V["ctry"][TEST], return_inverse=True)[1]
    coastlines()
    figures_2_and_3()
    figures_4_and_5()
    figure_6()
    figure_7()
    figure_8()
    supplementary_figures()
    np.savez_compressed(OUT + "/figures/fig_data.npz", **D)
    print(len(D), "arrays")
