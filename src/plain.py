"""The central idea without the other parts, detectors with fewer readings, and the share of the label error that trees can predict from all inputs of the warning.  Arguments: K selection"""

import sys, time
from petri import *
from build import BNAMES

K, rep = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
h = D.hist
R = {}
nm = np.array([str(n) for n in BNAMES])
off = np.array([int(n.split("@")[1][:-1]) if "@" in n else 99 for n in nm])
S_ = {
    "all readings": np.arange(len(nm)),
    "after the window": np.where(np.isin(off, [15, 18]))[0],
    "before": np.where(np.isin(off, [-3, 0]))[0],
}
for k, c in S_.items():
    m = boost(D.B[g][:, h][:, :, c].reshape(-1, len(c)), D.y[g][:, h].reshape(-1), rep, **small(K, n_jobs=nj))
    R[k] = np.array([score(D.y[i, h], m.predict(D.B[i, h][:, c])) for i in target])
    print(k, len(c), np.nanmean(R[k], 0).round(4), round(time.time() - t0), flush=True)
p = Petrichor(D, seed=rep, pool=A, nj=nj, say=False, past=False).read(
    g, D.y, a=0.0, need=target, both_years=False
)
O = p.run(target, rep, extras=False)
R["detector labels, one forecaster"] = evaluate(D, target, O["shared"])
print(
    "central idea",
    np.nanmean(R["detector labels, one forecaster"], 0).round(4),
    round(time.time() - t0),
    flush=True,
)
if rep == 0 and K == 3:
    p = Petrichor(D, seed=rep, pool=A, nj=nj).read(g, D.y, need=target)
    q = p.q
    E = []
    for i in target:  # how much of the label error can a tree model predict from the inputs of the warning?
        e = q[i] - D.y[i]
        X = p.XF[i]
        a, b = D.hist, D.test
        f = np.isfinite(e[a])
        m = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=7,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            verbose=-1,
            n_jobs=nj,
            random_state=0,
        ).fit(X[a][f], e[a][f])
        u = np.isfinite(e[b])
        r = m.predict(X[b][u])
        E.append((1 - ((e[b][u] - r) ** 2).sum() / (e[b][u] ** 2).sum(), r.std()))
    R["error"] = np.array(E)
    print(
        "error explained by trees",
        R["error"].mean(0).round(4),
        np.percentile(R["error"][:, 0], [25, 50, 75]).round(4),
        round(time.time() - t0),
        flush=True,
    )
pd.to_pickle(R, f"{CACHE}/res/plain_K{K}_r{rep}.pkl")
print("DONE")
