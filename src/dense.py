"""All other stations have a rain record: the 94 development stations and two thirds of the test stations are gauge stations.  Arguments: selection"""

import sys, time
from petri import *

rep = int(sys.argv[1])
t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
h, te = D.hist, D.test
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
fo = np.random.default_rng(1000 + rep).permutation(len(target)) % 3
S = {k: np.zeros((len(target), 2)) for k in ("LightGBM", "full", "shared", "local rain record", "detector")}
for f in range(3):
    tg, g = target[fo == f], np.r_[A, target[fo != f]]
    p = Petrichor(D, seed=rep, pool=A, nj=nj).read(g, D.y, need=tg, both_years=False)
    m, b = p.network(tg[:0], tg, step=2)
    z = boost(
        D.X[g][:, h][:, ::3].reshape(-1, D.X.shape[2]),
        D.y[g][:, h][:, ::3].reshape(-1),
        rep,
        num_leaves=31,
        min_child_samples=300,
        n_estimators=250,
        n_jobs=nj,
    )
    for j, i, bi in zip(np.where(fo == f)[0], tg, b):
        F = p.basis(i, bi)
        k_ = F.shape[1] - 1
        m0, lam = np.r_[1.0, np.zeros(k_)], np.r_[5.0, np.full(k_, 30.0)]
        w = p.update(F[h], p.q[i, h], m0, lam)
        w2 = p.update(F[h], D.y[i, h], m0, lam)
        for k, v in (
            ("LightGBM", logit(z.predict(D.X[i]))),
            ("full", F @ w[:-1] + w[-1]),
            ("shared", bi),
            ("local rain record", F @ w2[:-1] + w2[-1]),
        ):
            S[k][j] = score(D.y[i, te], v[te])
        S["detector"][j] = score(D.y[i, h], p.q[i, h])
    print(
        f,
        {k: np.nanmean(v[fo <= f], 0).round(4).tolist() for k, v in S.items()},
        round(time.time() - t0),
        flush=True,
    )
np.savez(f"{CACHE}/res/dense_r{rep}.npz", **{k.replace(" ", "_"): v for k, v in S.items()})
d = S["full"][:, 0] - S["LightGBM"][:, 0]
print("gain", d.mean().round(4), (d > 0).sum(), "DONE")
