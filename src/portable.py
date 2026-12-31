"""Transfer of detectors and forecasters between climates and between single stations.  The rain records of all stations are used.  Arguments: [nosky]"""

import sys, time
from petri import *
from build import BSKY, XFSKY

D = Data()
nosky = "nosky" in sys.argv
if nosky:
    D.B, D.X = D.B[:, :, ~BSKY], D.X[:, :, ~XFSKY]
t0 = time.time()
cl = D.cl
cold = cl[:, 3] - cl[:, 4] / 2
Z = np.select([cold >= 17, (cl[:, 6] < 58), cold < 0, cl[:, 0] < 0], [0, 1, 4, 3], 2)
NM = ["Tropical", "Dry", "Mild north", "Mild south", "Snow"]
print([int((Z == k).sum()) for k in range(5)], flush=True)
h, te = D.hist, D.test
fl = lambda A, ix: A[ix][:, h].reshape(-1, A.shape[2])
X = D.X
NT = int(os.environ.get("OMP_NUM_THREADS", 2))
M = {k: np.zeros((3, 5, 5)) for k in ("detector", "forecaster")}
S_ = lambda m, A, i, sl: score(D.y[i, sl], m.predict(A[i, sl]))[0]
for r in range(3):
    rg = np.random.default_rng(50 + r)
    for a in range(5):
        src = rg.permutation(np.where(Z == a)[0])[:10]
        mr, mf = boost(fl(D.B, src), fl(D.y[:, :, None], src)[:, 0], r, **small(10, n_jobs=NT)), boost(
            fl(X, src), fl(D.y[:, :, None], src)[:, 0], r, **small(10, n_jobs=NT)
        )
        for b in range(5):
            o = [i for i in np.where(Z == b)[0] if i not in src]
            o = rg.permutation(o)[:24]
            M["detector"][r, a, b] = np.nanmean([S_(mr, D.B, i, te) for i in o])
            M["forecaster"][r, a, b] = np.nanmean([S_(mf, X, i, te) for i in o])
    print(r, round(time.time() - t0), flush=True)
for k in M:
    print(k, "\n", M[k].mean(0).round(3))
rg = np.random.default_rng(9)
src = np.concatenate([rg.permutation(np.where(Z == a)[0])[:8] for a in range(5)])
tg = np.concatenate([rg.permutation(np.setdiff1d(np.where(Z == a)[0], src))[:14] for a in range(5)])
P = np.zeros((2, len(src), len(tg)))
for q, s in enumerate(src):
    mr, mf = boost(fl(D.B, [s]), D.y[s, h], 0, **small(1, n_jobs=NT)), boost(
        fl(X, [s]), D.y[s, h], 0, **small(1, n_jobs=NT)
    )
    for j, i in enumerate(tg):
        P[0, q, j], P[1, q, j] = S_(mr, D.B, i, te), S_(mf, X, i, te)
print("one to one", np.nanmean(P, (1, 2)).round(3), round(time.time() - t0))
index = indices(
    cl, not nosky
)  # without a cloud sensor, the climate distance does not use the mean cloud cover
mu, sd = index.mean(0), index.std(0)
cd = np.sqrt((((index[src][:, None] - index[tg][None]) / sd) ** 2).mean(2))
np.savez(
    CACHE + f"/res/portable{'_nosky' if nosky else ''}.npz",
    Z=Z,
    names=np.array(NM),
    P=P,
    src=src,
    tg=tg,
    cd=cd,
    **M,
)
print("DONE")
