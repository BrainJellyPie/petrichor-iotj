"""U.S. Climate Reference Network: Table S-XXV."""

from common import *

runs = {K: load(f"crn_K{K}") for K in (0, 1, 3, 10, 94)}
r = np.random.default_rng(0)
t = {}
for K, d in runs.items():
    s = {m: mean(d, m) for m in sorted({m for q in d.values() for m in q["R"]} - {"shared", "first day"})}
    t[K] = {SHOWN.get(m, m): np.nanmean(x) for m, x in s.items()}
    others = [m for m in s if m not in OWN]
    if others:
        best = max(others, key=lambda m: np.nanmean(s[m]))
        g = s["full"] - s[best]
        b = [g[r.integers(0, len(g), len(g))].mean() for _ in range(4000)]
        t[K] |= {
            "Gain over best": g.mean(),
            "Lower limit": np.percentile(b, 2.5),
            "Upper limit": np.percentile(b, 97.5),
        }
        state = np.array([n[:2] for n in d[0]["names"].astype(str)])
        groups = [np.where(state == u)[0] for u in np.unique(state)]
        b = [
            g[np.concatenate([groups[k] for k in r.integers(0, len(groups), len(groups))])].mean()
            for _ in range(4000)
        ]
        print(
            f"K={K}: best alternative {best}; interval for samples of {len(groups)} states or provinces",
            np.percentile(b, [2.5, 97.5]).round(1),
        )
save(pd.DataFrame(t), "tableS25_reference_network")
c = np.load(WORK + "/crn.npz", allow_pickle=True)
a, b = c["cl_isd"], c["cl"]
nearest = lambda x: np.median(
    np.sqrt((((x[:, None] - a[DEVELOPMENT][None]) / a[DEVELOPMENT].std(0)) ** 2).mean(2)).min(1)
).round(2)
print(
    "median climate distance to the nearest development station:",
    nearest(b),
    "and for the test stations of the ISD",
    nearest(a[TEST]),
)
print("stations:", ", ".join(c["names"].astype(str)).replace("_", " "))
