"""Worth of hindsight labels: a small model is trained for each station alone, with n days of its rain record or with n days of hindsight labels."""

import time
from petri import *

D = Data()
target = np.where(~np.load(CACHE + "/dev.npy"))[0]
h, te = D.hist, D.test
t0 = time.time()
N = [5, 10, 20, 40, 80, 160, 320]
R = 4
Q = {K: np.load(f"{CACHE}/res/sky_full_K{K}_r0_pred.npz")["q"].astype(np.float32) for K in (0, 1, 3)}
X = D.X[:, :, :26]
dv = np.where(np.load(CACHE + "/dev.npy"))[0]
mu, sd = np.nanmean(X[dv][:, h], (0, 1)), np.nanstd(X[dv][:, h], (0, 1))
Z = np.nan_to_num(np.clip((X - mu) / sd, -5, 5)).astype(float)
nd = (h.stop - h.start) // 8
out = np.full((len(target), 1 + len(Q), len(N), R), np.nan)
rho = np.full((len(target), len(Q)), np.nan)
for j, i in enumerate(target):
    y = D.y[i, h]
    F, Ft = Z[i, h], Z[i, te]
    r = np.random.default_rng(i)
    f = np.isfinite(y)
    for k, K in enumerate(Q):
        rho[j, k] = np.corrcoef(Q[K][i, h][f], y[f])[0, 1]
    for q, n in enumerate(N):
        for e in range(R if n < 320 else 1):
            days = r.permutation(nd)[: min(n, nd)]
            ix = (days[:, None] * 8 + np.arange(8)).ravel()
            for a, lab in enumerate([y] + [Q[K][i, h] for K in Q]):
                t = lab[ix]
                g = np.isfinite(t)
                out[j, a, q, e] = score(
                    D.y[i, te], Ft @ blr(F[ix][g], t[g], np.zeros(26), np.full(26, 3.0), 15)[:-1]
                )[0]
M = np.nanmean(out, 3)
np.savez(CACHE + "/res/exchange.npz", M=M, rho=rho, N=np.array(N), K=np.array(list(Q)))
print(
    pd.DataFrame(np.nanmean(M, 0), index=["gauge"] + [f"hindsight K={K}" for K in Q], columns=N)
    .round(4)
    .to_string()
)
print("rho^2", (rho**2).mean(0).round(3), round(time.time() - t0))
