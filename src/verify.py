"""Independent check of the main scores: rank-sum AUROC from the stored warnings and from labels that are computed again from the hourly reports."""

import os, numpy as np, pandas as pd
from scipy.stats import rankdata

C = os.environ["ADAGE_CACHE"]
v = np.load(C + "/views.npz", allow_pickle=True)
wet = np.load(C + "/wet_hourly.npy")
dev = np.load(C + "/dev.npy")


def auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


for K in (0, 1, 3, 10, 94):
    f = f"{C}/res/sky_full_K{K}_r0"
    if not os.path.exists(f + "_pred.npz"):
        continue
    z, r = np.load(f + "_pred.npz"), pd.read_pickle(f + ".pkl")
    tg = r["target"]
    assert not dev[tg].any() and dev[r["g"]].all() and not set(tg) & set(r["g"])
    worst = 0
    out = {}
    for m in [k for k in z.files if k != "q"]:
        nm = next((k for k in r["R"] if k.replace(" ", "_").replace(",", "") == m), None)
        P = z[m].astype(np.float64)
        a = np.full(len(tg), np.nan)
        for j, i in enumerate(tg):
            h = 3 * np.arange(2920, 2920 + P.shape[1])
            w = np.stack(
                [np.where(h + q < 17520, wet[i, np.minimum(h + q, 17519)], np.nan) for q in range(1, 13)], 1
            )
            y = np.where(np.isfinite(w).sum(1) >= 9, (np.nansum(w, 1) > 0).astype(float), np.nan)
            g = np.isfinite(y) & np.isfinite(P[j])
            if 0 < y[g].sum() < g.sum():
                a[j] = auc(y[g], P[j][g])
        d = np.nanmax(np.abs(a - r["R"][nm][:, 0]))
        worst = max(worst, d)
        out[nm] = np.nanmean(a)
    print(
        f'K={K}: {len(out)} methods, {len(tg)} test stations, largest difference from the stored score {worst:.1e}; ours {out["full"] * 100:.2f}'
    )
