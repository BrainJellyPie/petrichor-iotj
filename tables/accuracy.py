"""Main comparison: Table I and Tables S-III to S-IX, S-XI, S-XIII, S-XIV and S-XV."""

from common import *

KS = (1, 3, 10, 94)
SKY = {K: compared(load(f"sky_full_K{K}")) for K in KS}
BASIC = {K: compared(load(f"basic_full_K{K}")) for K in KS}
NO_CLOUD_RULES = pd.read_pickle(RES + "/rules_nocloud.pkl")


def scores(kit, runs, K):
    """AUROC of each station for PETRICHOR, the reference with a local rain record, and all alternatives."""
    s = {m: mean(runs, m) for m in ["full", "local rain record", *alternatives(runs)]}
    if kit == "basic":
        s = {m: x for m, x in s.items() if m not in RULES} | {
            m: 100 * r[:, 0] for m, r in NO_CLOUD_RULES.items()
        }
    return s


def main_comparison():
    t, gains = {}, {}
    for kit, all_runs in (("sky", SKY), ("basic", BASIC)):
        for K in KS:
            s = scores(kit, all_runs[K], K)
            name = f"{'all instruments' if kit == 'sky' else 'no cloud sensor'}, K={K}"
            t[name] = {SHOWN.get(m, m): np.nanmean(x) for m, x in s.items()}
            best = max((m for m in s if m not in OWN), key=lambda m: np.nanmean(s[m]))
            d = s["full"] - s[best]
            lo, hi = interval(d)
            gains[name] = {
                "best alternative": best,
                "gain": round(d.mean(), 2),
                "lower": round(lo, 2),
                "upper": round(hi, 2),
                "stations with gain": int((d > 0).sum()),
            }
    t = pd.DataFrame(t)
    save(t.sort_values(t.columns[1], ascending=False), "table1_auroc")
    save(pd.DataFrame(gains).T, "table1_gain")


def all_scores():
    t = {}
    for K, runs in SKY.items():
        full = mean(runs, "full")
        for m in ["full", *alternatives(runs), "local rain record"]:
            a, p, g = mean(runs, m), mean(runs, m, 1), mean(runs, m, 0, "G")
            t[SHOWN.get(m, m), f"K={K}"] = {
                "AUROC": np.nanmean(a),
                "AP": np.nanmean(p),
                "Totals": np.nan if g is None else np.nanmean(g),
                "Better": np.nan if m == "full" else (full > a).sum(),
            }
    t = pd.DataFrame(t).T.unstack().swaplevel(axis=1)
    order = [(f"K={K}", c) for K in KS for c in ("AUROC", "AP", "Totals", "Better")]
    save(t[order].sort_values(("K=3", "AUROC"), ascending=False), "tableS3_all_methods")


def steps_of_the_method():
    t = {}
    for K in (0, 1, 2, 3, 5, 10, 30, 94):
        runs = compared(load(f"sky_full_K{K}"))
        t[K] = {
            "selections": len(runs),
            **{
                m: np.nanmean(mean(runs, m))
                for m in ("detector", "shared", "first day", "full", "local rain record")
            },
        }
        t[K]["s.d."] = (
            np.std([100 * np.nanmean(d["R"]["full"][:, 0]) for d in runs.values()], ddof=1)
            if len(runs) > 1
            else np.nan
        )
    save(pd.DataFrame(t).T, "tableS4_steps")


def by_climate():
    runs, z = SKY[3], ZONE[TEST]
    s = scores("sky", runs, 3)
    t = {
        SHOWN.get(m, m): [np.nanmean(s[m][z == k]) for k in range(5)]
        for m in ("full", "Forecast + detect", "LightGBM", "local rain record")
    }
    best = [max((m for m in s if m not in OWN), key=lambda m: np.nanmean(s[m][z == k])) for k in range(5)]
    t["Best alternative"] = [np.nanmean(s[m][z == k]) for k, m in enumerate(best)]
    t["Detector"] = [np.nanmean(mean(runs, "detector")[z == k]) for k in range(5)]
    d = s["full"] - s["Forecast + detect"]
    t["Stations with gain"] = [(d[z == k] > 0).sum() for k in range(5)]
    t["Stations"] = [(z == k).sum() for k in range(5)]
    save(pd.DataFrame(t, index=ZONES).T, "tableS5_climates")
    print("best alternatives:", dict(zip(ZONES, best)))


def more_selections():
    t, r = {}, np.random.default_rng(0)
    methods = [
        "full",
        "Forecast + detect",
        "Self-training",
        "Future-guided learning",
        "CORAL",
        "LightGBM",
        "Logistic regression",
    ]
    for K in (1, 3):
        runs = {**{q: d["R"] for q, d in load(f"sel_K{K}").items()}, **{q: d["R"] for q, d in SKY[K].items()}}
        x = {m: 100 * np.stack([runs[q][m][:, 0] for q in sorted(runs)]) for m in methods}
        d = x["full"] - x["Forecast + detect"]
        b = [d[r.integers(0, len(d), len(d))][:, i].mean() for i in SAMPLES]
        t[f"K={K}, mean"] = {
            **{SHOWN.get(m, m): x[m].mean() for m in methods},
            "Gain": d.mean(),
            "Lower": np.percentile(b, 2.5),
            "Upper": np.percentile(b, 97.5),
            "Selections": len(runs),
            "Selections with gain": (d.mean(1) > 0).sum(),
        }
        t[f"K={K}, s.d."] = {SHOWN.get(m, m): x[m].mean(1).std(ddof=1) for m in methods}
    save(pd.DataFrame(t), "tableS6_selections")


def climate_distance():
    c = (CLIMATE - CLIMATE[DEVELOPMENT].mean(0)) / CLIMATE[DEVELOPMENT].std(0)
    t = {}
    for K, runs in SKY.items():
        s = scores("sky", runs, K)
        best = max((m for m in s if m not in OWN), key=lambda m: np.nanmean(s[m]))
        rows = []
        for d in runs.values():
            dist = np.sqrt(((c[TEST][:, None] - c[d["g"]][None]) ** 2).mean(2)).min(1)
            third = np.asarray(pd.qcut(dist, 3, labels=False))
            other = lambda m: d["R"].get(m, runs[0]["R"][m])  # the rules are the same for all selections
            gain = lambda m: 100 * (d["R"]["full"][:, 0] - other(m)[:, 0])
            rows.append(
                [
                    [
                        dist[third == q].mean(),
                        np.nanmean(gain(best)[third == q]),
                        np.nanmean(gain("LightGBM")[third == q]),
                    ]
                    for q in range(3)
                ]
            )
        for k, name in enumerate(("Distance", "Best", "LightGBM")):
            t[f"K={K}", name] = np.mean(rows, 0)[:, k]
    save(pd.DataFrame(t, index=["Near", "Middle", "Far"]), "tableS7_climate_distance")


def climate_inputs():
    t = {}
    for K in (3, 10, 94):
        x = load(f"climlgb_sky_K{K}").values()
        m = lambda k, c: np.mean([100 * np.nanmean(d[k][:, c]) for d in x])
        t[f"K={K}"] = {
            "Instruments, trees of the detector": m("settings of the detector", 1),
            "Instruments and climate, trees of the detector": m("settings of the detector", 0),
            "Instruments and climate, trees of the forecaster": m("settings of the shared forecaster", 0),
            "PETRICHOR": np.nanmean(mean(SKY[K], "full")),
        }
    save(pd.DataFrame(t), "tableS8_climate_inputs")


def parts():
    full = {K: load(f"sky_full_K{K}") for K in (1, 3)}

    def change(tag, K, method="full"):
        """Difference of a variant from the full method for the same selections."""
        d = load(f"sky_{tag}_K{K}")
        k = sorted(set(d) & set(full[K]))
        return len(k), 100 * np.nanmean(
            [d[q]["R"][method][:, 0] - full[K][q]["R"]["full"][:, 0] for q in k], 0
        )

    def inside(a, b):
        d = full[3]
        return len(d), 100 * np.nanmean([q["R"][a][:, 0] - q["R"][b][:, 0] for q in d.values()], 0)

    idea = load("plain_K3")
    idea = len(idea), 100 * np.mean(
        [d["detector labels, one forecaster"][:, 0] - full[3][q]["R"]["full"][:, 0] for q, d in idea.items()],
        0,
    )
    rows = {
        "All hindsight labels in training": change("nonet", 3, "shared"),
        "Local update": inside("first day", "full"),
        "Hindsight labels in the shared forecaster": change("nonet", 3),
        "Full course of the readings": change("simple", 3),
        "Climate prior, first day": inside("shared", "first day"),
        "Agreement of the indicators, K=3": change("noagree", 3),
        "Recent rain": change("nomemory", 3),
        "Agreement of the indicators, K=1": change("noagree", 1),
        "Climate prior, after one year": inside("no climate prior", "full"),
        "Probabilities as labels": change("hard", 3),
        "Sayings as inputs": change("nosay", 3),
        "All parts except the central idea": idea,
    }
    save(
        pd.DataFrame(
            {
                k: dict(zip(("Selections", "Change", "Lower", "Upper"), (n, np.nanmean(d), *interval(d))))
                for k, (n, d) in rows.items()
            }
        ).T,
        "tableS9_parts",
    )
    d = (
        np.mean(
            [
                q["detector labels, one forecaster"][:, 0] - full[3][r]["R"]["Forecast + detect"][:, 0]
                for r, q in load("plain_K3").items()
            ],
            0,
        )
        * 100
    )
    print(
        "central idea compared with Forecast + detect:",
        d.mean().round(2),
        "points, larger for",
        (d > 0).sum(),
        "stations",
    )


def rain_records():
    t = pd.read_pickle(RES + "/totals_K3_r0.pkl")
    rows = {
        (f"Three stations, {a}", b): {"PETRICHOR": t[a, "full", b], "LightGBM": t[a, "LightGBM", b]}
        for b in ("present weather", "gauge totals")
        for a in ("present weather", "gauge totals")
    }
    d = np.load(RES + "/dense_r0.npz")
    rows["All other stations, present weather", "present weather"] = {
        "PETRICHOR": d["full"],
        "LightGBM": d["LightGBM"],
        "Local record": d["local_rain_record"],
    }
    save(
        pd.DataFrame({k: {m: 100 * np.nanmean(x[:, 0]) for m, x in r.items()} for k, r in rows.items()}).T,
        "tableS11_rain_records",
    )
    print(
        "all other stations: gain over LightGBM for",
        (d["full"][:, 0] > d["LightGBM"][:, 0]).sum(),
        "stations",
    )
    s = 100 * np.nanmean(np.load(RES + "/fullrecord_K3_r0.npz")["S"], 0)
    print("local rain record as labels", s[1].round(2), "and also as recent rain", s[2].round(2))


def horizons():
    t = {}
    for h in (6, 12, 24):
        runs = {r: d for r, d in load("sky_full_K3", "" if h == 12 else f"_hz{h}").items() if r < 2}
        names = [
            m
            for m in load("sky_full_K3", "_hz6")[0]["R"]
            if m in OWN | set(alternatives(runs)) and m not in ("shared", "first day", "no climate prior")
        ]
        t[f"{h} h"] = {SHOWN.get(m, m): np.nanmean(mean(runs, m)) for m in names}
        if h == 12:
            t["12 h"]["Forecast + detect"] = np.nanmean(mean(runs, "Forecast + detect"))
        else:
            t[f"{h} h"]["Forecast + detect"] = np.mean(
                [100 * np.nanmean(np.load(f"{RES}/hzforecast_{h}_r{r}.npz")["S"][:, 0]) for r in (0, 1)]
            )
    save(pd.DataFrame(t).sort_values("12 h", ascending=False), "tableS14_horizons")


def label_sources():
    z = ZONE[TEST]
    names = {
        "hindsight": "Detector",
        "reanalysis": "Reanalysis",
        "satellite": "Satellite",
        "reanalysis + detector": "Detector and reanalysis",
        "satellite + detector": "Detector and satellite",
    }
    runs = {
        "K=3": load("labelsource_sky_K3"),
        "K=0": load("labelsource_sky_K0"),
        "no cloud sensor": load("labelsource_basic_K3"),
    }
    t = {}
    for n, shown in names.items():
        for k, d in runs.items():
            t[k, "labels"] = t.get((k, "labels"), {}) | {
                shown: np.nanmean([100 * np.nanmean(q["out"][n]["label"]) for q in d.values()])
            }
            w = 100 * np.mean([q["out"][n]["warning"][:, 0] for q in d.values()], 0)
            t[k, "warnings"] = t.get((k, "warnings"), {}) | {shown: np.nanmean(w)}
            if k == "K=3":
                a = 100 * np.mean([q["out"][n]["label"] for q in d.values()], 0)
                for q, c in enumerate(ZONES):
                    t["warnings, K=3", c] = t.get(("warnings, K=3", c), {}) | {shown: np.nanmean(w[z == q])}
                    t["labels, K=3", c] = t.get(("labels, K=3", c), {}) | {shown: np.nanmean(a[z == q])}
    save(pd.DataFrame(t), "tableS15_label_sources")
    print("stations covered by the satellite product:", int(runs["K=3"][0]["sat"].sum()))


if __name__ == "__main__":
    main_comparison()  # includes Table S-XIII (columns without a cloud sensor)
    all_scores()
    steps_of_the_method()
    by_climate()
    more_selections()
    climate_distance()
    climate_inputs()
    parts()
    rain_records()
    horizons()
    label_sources()
