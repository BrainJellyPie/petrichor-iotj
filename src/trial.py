"""Support of each saying for each station: difference of the rain frequency when the saying announces rain, from different labels of 2022 and from the rain record of 2023."""

import sys
from petri import *
import baselines as bl
from adages import KEYS, LABEL

D = Data()
dev = np.load(CACHE + "/dev.npy")
target = np.where(~dev)[0]
h, te = D.hist, D.test


def verdict(L, t):
    """Support of all sayings for all stations; NaN if one of the two groups has fewer than 25 windows."""
    out = np.full((len(L), D.J), np.nan)
    for i in range(len(L)):
        f = np.isfinite(t[i])
        l, y = L[i][f], t[i][f]
        for j in range(D.J):
            up, dn, si = l[:, j] == 1, l[:, j] == -1, l[:, j] == 0
            a, b = (up, dn) if up.sum() and dn.sum() else ((up, si) if up.sum() else (si, dn))
            if a.sum() >= 25 and b.sum() >= 25:
                out[i, j] = y[a].mean() - y[b].mean()
    return out


Lh, Lt = D.L[:, h], D.L[:, te]
V = {"rain record 2023": verdict(Lt, D.y[:, te]), "rain record 2022": verdict(Lh, D.y[:, h])}
for K in (0, 1, 3):
    V[f"detector, K={K}"] = verdict(
        Lh, np.load(f"{CACHE}/res/sky_full_K{K}_r0_pred.npz")["q"].astype(np.float32)[:, h]
    )
F = D.L[target][:, h].reshape(-1, D.J)[::3].astype(np.float32)
wm, ws = bl.metal(F), bl.squid(F)
base = 0.25
soft = lambda z: np.stack([sig((a - np.quantile(a, 1 - base)) / (a.std() + 1e-6) * 2) for a in z])
V["Snorkel"] = verdict(Lh, soft(Lh @ wm))
V["FlyingSquid"] = verdict(Lh, soft(Lh @ ws))
V["majority"] = verdict(Lh, soft(Lh.sum(2).astype(float)))
V["Dawid-Skene"] = verdict(Lh, np.stack([sig(bl.ds(Lh[i], Lh[i])[0]) for i in range(D.S)]))
V["LightGBM"] = None
g = np.random.default_rng(300).permutation(np.where(dev)[0])[:3]
m = boost(D.X[g][:, h].reshape(-1, D.X.shape[2]), D.y[g][:, h].reshape(-1), 0, **small(3))
V["LightGBM"] = verdict(Lh, np.stack([m.predict(D.X[i, h]) for i in range(D.S)]))
T = V["rain record 2023"][target]
speak = np.abs(Lt).mean(1)
n = (Lt != 0).sum(1)[target]
se = np.sqrt(0.25 / np.maximum(n, 1)) * 2.5
sure = np.isfinite(T) & (np.abs(T) > 2 * se)
print(
    "pairs",
    np.isfinite(T).sum(),
    "clear verdicts",
    sure.sum(),
    "sayings that mislead (clear, negative)",
    (sure & (T < 0)).sum(),
)
for k, v in V.items():
    a = v[target]
    f = np.isfinite(a) & np.isfinite(T)
    s = f & sure
    w = [np.corrcoef(a[f[:, j], j], T[f[:, j], j])[0, 1] for j in range(D.J) if f[:, j].sum() > 30]
    print(
        f"{k:28s} r {np.corrcoef(a[f], T[f])[0, 1]:.3f}  MAE {np.abs(a[f] - T[f]).mean():.3f}  sign right on clear {np.mean(np.sign(a[s]) == np.sign(T[s])):.3f}  across stations within a saying {np.mean(w):.3f}"
    )
np.savez(
    CACHE + "/res/trial.npz",
    keys=np.array(KEYS),
    target=target,
    sure=sure,
    speak=speak,
    **{k.replace(" ", "_").replace(",", "").replace("=", ""): v for k, v in V.items()},
)
