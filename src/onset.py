"""Mean departure of the air from its usual value for the month and hour around rain onsets after 12 dry hours (Fig. 2(a))."""

import os, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
W = os.environ["ADAGE_CACHE"]
os.makedirs(W + "/fig", exist_ok=True)
wet = np.load(W + "/wet_hourly.npy")
v = np.load(W + "/views.npz", allow_pickle=True)
cl = v["cl"]
cold = cl[:, 3] - cl[:, 4] / 2
Z = np.select([cold >= 17, cl[:, 6] < 58, cold < 0, cl[:, 0] < 0], [0, 1, 4, 3], 2)
H = np.load(W + "/hourly_state.npy", mmap_mode="r")
rel = np.arange(-24, 37)
names = ["temperature", "dew-point gap", "dew point", "pressure", "wind speed", "cloud", "cloud base"]
n = len(cl)
S = np.full((n, len(names), len(rel)), np.nan)
N = np.zeros(n, int)
hrs = np.arange(17520)
mo = pd.date_range("2022-01-01", periods=17520, freq="h").month.values
for i in range(n):
    T, Td, P, ws, wd, cc, ce = np.array(H[i]).T
    A = np.stack(
        [T, np.maximum(T - Td, 0), Td, P, ws, cc, np.minimum(np.nan_to_num(ce, nan=7600.0), 7600) / 1000]
    )
    lh = np.round((hrs % 24 + cl[i, 1] / 15) % 24).astype(int) % 24
    key = mo * 24 + lh
    An = np.stack([a - pd.Series(a).groupby(key).transform("mean").values for a in A])
    An /= np.nanstd(An, 1, keepdims=True)
    w = np.nan_to_num(wet[i])
    c = np.r_[0, np.cumsum(w)]
    on = [h for h in np.where((w > 0) & (hrs >= 48) & (hrs < 17480))[0] if c[h] - c[h - 12] == 0]
    N[i] = len(on)
    if len(on) > 10:
        S[i] = np.nanmean(np.stack([An[:, h + rel[0] : h + rel[-1] + 1] for h in on]), 0)
np.savez(W + "/fig/onset.npz", S=S, N=N, Z=Z, rel=rel, names=np.array(names))
print("onsets", N.sum(), "stations per zone", np.bincount(Z))
