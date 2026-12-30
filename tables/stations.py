"""Stations by climate, groups of the test stations and random selections of the gauge stations: Tables S-I, S-XXVII and S-XXX."""

from common import *

rain = np.nanmean(Y[TEST], 1)  # share of windows with rain at each test station
t = {}
for k, name in enumerate(ZONES):
    a, b = ZONE[DEVELOPMENT] == k, ZONE[TEST] == k
    t[name] = {"Development": a.sum(), "Test": b.sum(), "Rain": 100 * np.nanmean(rain[b])}
t["All"] = {"Development": len(DEVELOPMENT), "Test": len(TEST), "Rain": 100 * np.nanmean(rain)}
save(pd.DataFrame(t).T, "tableS1_climates", 1)
q = pd.read_csv(WORK + "/quality.csv").set_index("id").loc[IDS]
country = V["ctry"]
print(
    "countries:",
    len(set(country)),
    "development",
    len(set(country[DEV])),
    "test",
    len(set(country[~DEV])),
    "| kappa: median",
    q.kappa.median().round(2),
    "quartiles",
    q.kappa.quantile([0.25, 0.75]).round(2).tolist(),
)
g = {
    f"selection {r + 1}": "".join(
        str(k + 1) for k in np.random.default_rng(1000 + r).permutation(len(TEST)) % 3
    )
    for r in range(9)
}
save(pd.DataFrame({"group (1, 2, or 3) of each test station": g}), "tableS27_groups")
s = {
    (K, r + 1): ", ".join(IDS[i] for i in np.random.default_rng(100 * K + r).permutation(DEVELOPMENT)[:K])
    for K, n in ((1, 9), (3, 9), (10, 2))
    for r in range(n)
}
save(pd.DataFrame({"gauge stations": s}), "tableS30_selections")
