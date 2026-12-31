"""LightGBM with the climate indices of the station as further inputs (16 with all instruments).  Arguments: K selection sky|basic"""

import sys, time
from petri import *

K, rep, kit = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
t0 = time.time()
v = np.load(CACHE + "/views.npz", allow_pickle=True)
Y, cl = v["y"], v["cl"]
X = np.load(CACHE + "/X.npy", mmap_mode="r")
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
h, te = ARCHIVE, SCORED
xi = np.arange(len(XFN)) if kit == "sky" else NOSKY_X
C = indices(cl, kit == "sky")
Xg = np.array(X[g][:, h])[:, :, xi]
y = Y[g][:, h].reshape(-1)
o = {}
for nm, kw in (
    ("settings of the detector", small(K)),
    ("settings of the shared forecaster", dict(num_leaves=31, min_child_samples=300, n_estimators=250)),
):
    F = np.concatenate([Xg, np.repeat(C[g][:, None], Xg.shape[1], 1)], 2).reshape(-1, len(xi) + C.shape[1])
    m = boost(F, y, rep, **kw)
    m0 = boost(Xg.reshape(-1, len(xi)), y, rep, **kw)
    S = np.zeros((len(target), 2))
    for j, i in enumerate(target):
        Q = np.array(X[i, te])[:, xi]
        S[j] = (
            score(Y[i, te], m.predict(np.c_[Q, np.repeat(C[i][None], len(Q), 0)]))[0],
            score(Y[i, te], m0.predict(Q))[0],
        )
    o[nm] = S
    print(
        K,
        rep,
        kit,
        nm,
        "with climate",
        np.nanmean(S[:, 0]).round(4),
        "without",
        np.nanmean(S[:, 1]).round(4),
        round(time.time() - t0),
        flush=True,
    )
pd.to_pickle(o, f"{CACHE}/res/climlgb_{kit}_K{K}_r{rep}.pkl")
print("DONE")
