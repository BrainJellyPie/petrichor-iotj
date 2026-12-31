"""Length of the record, transfer between climates, and errors of the hindsight labels: Tables S-XXI and S-XXII and Section S-VI-C."""

from scipy.stats import spearmanr
from common import *
from adages import XNAMES


def length_of_the_record():
    e = np.load(RES + "/exchange.npz")
    M, N = 100 * e["M"], e["N"].astype(float)
    x = np.arange(len(N))
    days = lambda m, k: np.exp(np.interp(np.interp(m[k, -1], m[0], x), x, np.log(N)))
    m = np.nanmean(M, 0)
    names = ["Local rain record"] + [f"Hindsight labels, K={k}" for k in e["K"]]
    t = pd.DataFrame(m.T, index=[f"{int(n)} days" for n in N], columns=names)
    b = np.array([[days(np.nanmean(M[i], 0), k) for k in (1, 2, 3)] for i in SAMPLES])
    for name, v in (
        ("Equivalent days", [days(m, k) for k in (1, 2, 3)]),
        ("Lower", np.percentile(b, 2.5, 0)),
        ("Upper", np.percentile(b, 97.5, 0)),
    ):
        t.loc[name] = [np.nan, *v]
    save(t, "tableS21_length_of_record")


def transfer():
    p, q = np.load(RES + "/portable.npz"), np.load(RES + "/portable_nosky.npz")
    other = ~np.eye(5, dtype=bool)
    M = {k: 100 * p[k].mean(0) for k in ("detector", "forecaster")}
    plain = list(load("plain_K3").values())
    one = lambda z, k: 100 * np.nanmean(z["P"][k])
    t = {
        "Ten of one climate, same climate": [np.diag(m).mean() for m in M.values()],
        "Ten of one climate, other climates": [m[other].mean() for m in M.values()],
        "One": [one(p, 0), one(p, 1)],
        "One, without clouds": [one(q, 0), one(q, 1)],
        **{
            f"Three, {n}": [np.mean([100 * np.nanmean(d[k][:, 0]) for d in plain]), np.nan]
            for n, k in (
                ("all readings", "all readings"),
                ("15 and 18 h after t", "after the window"),
                ("t and 3 h before", "before"),
            )
        },
    }
    save(pd.DataFrame(t, index=["Detector", "Forecaster"]).T, "tableS22_transfer")
    for k, m in M.items():
        a, b = np.diag(m).mean(), m[other].mean()
        print(
            k,
            "loses",
            (a - b).round(1),
            "points or",
            (100 * (a - b) / (a - 50)).round(0),
            "% of its skill in another climate",
        )


def label_errors():
    """How much of the label error can be predicted from the inputs of the warning?  First selection of three gauge stations."""
    X = np.load(WORK + "/X.npy", mmap_mode="r")
    q = np.load(RES + "/sky_full_K3_r0_pred.npz")["q"].astype(float)
    share, spread = [], []
    for i in TEST:
        a, b = np.nan_to_num(np.array(X[i, YEAR22])), np.nan_to_num(np.array(X[i, YEAR23]))
        mu, sd = a.mean(0), a.std(0) + 1e-6
        a, b = np.clip((a - mu) / sd, -5, 5), np.clip((b - mu) / sd, -5, 5)
        e, f = (q - Y)[i, YEAR22], (q - Y)[i, YEAR23]
        u, v = np.isfinite(e), np.isfinite(f)
        c = e[u].mean()
        w = np.linalg.solve(a[u].T @ a[u] + 200 * np.eye(a.shape[1]), a[u].T @ (e[u] - c))
        p = b[v] @ w + c
        share.append(1 - ((f[v] - p) ** 2).sum() / (f[v] ** 2).sum())
        spread.append(p.std())
    share, spread = np.array(share), np.array(spread)
    r = load("sky_full_K3")[0]["R"]
    gap = 100 * (r["local rain record"][:, 0] - r["full"][:, 0])
    third = np.array_split(np.argsort(spread), 3)
    print(
        "explained share of the squared label error (%): mean",
        (100 * share.mean()).round(1),
        "quartiles",
        (100 * np.percentile(share, [25, 75])).round(1),
    )
    print(
        "rank correlation of the spread of the predicted error with the distance to the local rain record",
        spearmanr(spread, gap).statistic.round(2),
        "distance by thirds",
        [gap[k].mean().round(1) for k in third],
    )
    e = load("plain_K3")[0]
    print(
        "explained by trees (%): from the 58 instrument features",
        (100 * e["error, instruments"][:, 0].mean()).round(1),
        "and from all inputs of the warning",
        (100 * e["error"][:, 0].mean()).round(1),
    )
    cover, base = (np.array(X[:, YEAR22, XNAMES.index(k)])[TEST] for k in ("cc", "ceil"))
    e = (q - Y)[TEST][:, YEAR22]
    low = (cover >= 6) & (base < 800)
    m = np.array([np.nanmean(e[j][low[j]]) if low[j].sum() > 20 else np.nan for j in range(len(TEST))])
    print(
        "mean label error",
        np.nanmean(e).round(3),
        "under low overcast",
        np.nanmean(m).round(2),
        dict(zip(ZONES, [np.nanmean(m[ZONE[TEST] == k]).round(2) for k in range(5)])),
    )


def reanalysis_rain():
    """Total and largest hourly rain of the reanalysis in the 12 h after each step of 2022."""
    n = 8760 + 24
    x = np.full((n, len(Y)), np.nan)
    for m in range(1, 13):
        z, acc = np.load(f"{WORK}/cfs/2022{m:02d}.npz"), {}
        for rate, (day, hour, a, b) in zip(z["X"], z["T"]):
            k = (
                int(
                    np.datetime64(f"{str(day)[:4]}-{str(day)[4:6]}-{str(day)[6:]}T{hour:02d}", "h").astype(
                        int
                    )
                )
                - START
            )
            if b in (3, 6) and a == 0:
                acc[k, b] = rate * 3600 * b
        for (k, b), v in acc.items():
            if (b == 3 or (k, 3) in acc) and 0 <= k + b < n:
                x[k + b - 2 : k + b + 1] = np.maximum(v - (acc[k, 3] if b == 6 else 0), 0) / 3
    return x


def comparison_with_the_reanalysis():
    """Part of the predictable label error that changes the order of the warnings, for the detector and for the reanalysis."""
    steps = np.arange(240, 2900)
    X = np.load(WORK + "/X.npy", mmap_mode="r")
    q = np.load(RES + "/sky_full_K3_r0_pred.npz")["q"].astype(float)[:, 240:2900]
    y = Y[:, 240:2900]
    rain = reanalysis_rain()
    w = np.stack([rain[3 * steps + o] for o in range(1, 13)])
    lg = lambda a: np.log(a + 0.05)
    total, peak = w.sum(0).T, w.max(0).T
    F = np.stack([(lg(total) + 1.5) / 1.5, (lg(peak) + 2) / 1.5, (total > 0.1).astype(float)], 2)
    g = np.random.default_rng(300).permutation(DEVELOPMENT)[:3]
    a, b = np.concatenate(F[g]), np.concatenate(y[g])
    f = np.isfinite(b)
    c = blr(a[f], b[f].astype(float), np.zeros(3), 1.0, 30)
    product = sig(F @ c[:-1] + c[-1])
    block = np.arange(len(steps)) // 240 % 5
    rest = []
    for i in TEST:
        x = np.nan_to_num(np.array(X[i, 240:2900]))
        x = np.c_[(x - x.mean(0)) / (x.std(0) + 1e-6), np.ones(len(x))]
        f = np.isfinite(y[i])

        def predicted(e):
            p = np.full(len(e), np.nan)
            for k in range(5):
                tr, te = f & (block != k), f & (block == k)
                p[te] = x[te] @ np.linalg.solve(x[tr].T @ x[tr] + 30 * np.eye(x.shape[1]), x[tr].T @ e[tr])
            return p[f]

        base, o = predicted(y[i]), []
        for lab in (q[i], product[i]):
            e = predicted(lab - y[i])
            o.append((e - np.polyval(np.polyfit(base, e, 1), base)).std())
        rest.append(o)
    rest, z = np.array(rest), ZONE[TEST]
    print(
        "spread of the part that changes the order: detector and reanalysis",
        rest.mean(0).round(2),
        dict(zip(ZONES, [rest[z == k].mean(0).round(2).tolist() for k in range(5)])),
    )


if __name__ == "__main__":
    length_of_the_record()
    transfer()
    label_errors()
    comparison_with_the_reanalysis()
