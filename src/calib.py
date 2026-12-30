"""Predictions for the development stations that are not gauge stations: PETRICHOR and LightGBM treat them as stations without a gauge.
They serve to fit the scale and shift of the logits and the combination with the global forecast.  Arguments: K selection
"""

import sys, time
from petri import *

K, rep = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
D = Data()
A = np.where(np.load(CACHE + "/dev.npy"))[0]
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
target = np.setdiff1d(A, g)
p = Petrichor(D, seed=rep, pool=A, nj=nj).read(g, D.y, need=target)
z = p.run(target, rep, extras=False)["full"]
m = boost(p.flat(D.X, g), p.flat(D.y, g), rep, n_jobs=nj, **small(K))
lgbm = np.stack([logit(m.predict(D.X[i])) for i in target]).astype(np.float32)
np.savez(f"{CACHE}/res/calib_K{K}_r{rep}.npz", z=z, lgbm=lgbm, target=target)
print(
    "AUROC",
    np.nanmean(evaluate(D, target, z), 0).round(4),
    np.nanmean(evaluate(D, target, lgbm), 0).round(4),
    round(time.time() - t0),
    "s",
)
