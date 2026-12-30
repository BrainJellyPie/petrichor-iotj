"""Signs before rain and a trace after rain (Fig. 3): difference of the rain frequency with and without the sign for each station in 2022, in percentage points."""

import os, warnings, numpy as np

warnings.filterwarnings("ignore")
W = os.environ["ADAGE_CACHE"]
v = np.load(W + "/views.npz", allow_pickle=True)
H = np.load(W + "/hourly_state.npy", mmap_mode="r")
n, S = 2916, len(v["y"])
y = v["y"][:, :n]
P, ws, wd = (np.array(H[:, :8760, k]) for k in (2, 3, 4))
t = 3 * np.arange(n)


def difference(a, b, y, least=25):
    f = np.isfinite(y)
    a, b = a & f, b & f
    return 100 * (y[a].mean() - y[b].mean()) if min(a.sum(), b.sum()) >= least else np.nan


d = np.full((S, n), np.nan)
d[:, 8:] = P[:, t[8:]] - P[:, t[8:] - 24]
west = np.abs((wd[:, t] - 270 + 180) % 360 - 180) <= 45
known = np.isfinite(wd[:, t]) & (ws[:, t] > 0.5)
damp = v["V"][:, :n, 1] == 1  # vote of the indicator "small spread"
out = dict(
    fall=[difference(d[i] < 0, d[i] > 0, y[i]) for i in range(S)],
    west=[difference(west[i] & known[i], ~west[i] & known[i], y[i]) for i in range(S)],
    damp=[difference(damp[i], ~damp[i], y[i]) for i in range(S)],
)
os.makedirs(W + "/fig", exist_ok=True)
np.savez(W + "/fig/signs.npz", lat=v["cl"][:, 0], lon=v["cl"][:, 1], **out)
print(
    {
        k: (int(np.isfinite(x).sum()), round(float((np.array(x)[np.isfinite(x)] > 0).mean()), 2))
        for k, x in out.items()
    }
)
