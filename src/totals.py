"""Labels of the gauge stations from the totals of their rain gauge instead of present-weather reports.  Arguments: K selection"""

import sys, time
from petri import *
import baselines as bl

K, rep = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
h, te = D.hist, D.test
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
G01 = np.where(np.isfinite(D.gz), (D.gz >= 0.25).astype(np.float32), np.nan)
en = np.array([i for i in A if np.isfinite(G01[i, h]).sum() >= 1000])
g = np.random.default_rng(900 + 10 * K + rep).permutation(en)[:K]
print("stations with totals", len(en), "labels", [int(np.isfinite(G01[i, h]).sum()) for i in g])
out = {}
for nm, Y in (("present weather", D.y), ("gauge totals", G01)):
    p = Petrichor(D, seed=rep, pool=A, nj=nj).read(g, Y, need=target, both_years=False)
    O = p.run(target, rep, extras=False)
    m = boost(p.flat(D.X, g), p.flat(Y, g), rep, **small(K))
    O["LightGBM"] = np.stack([logit(m.predict(D.X[i])) for i in target])
    for k in ("full", "LightGBM"):
        out[nm, k, "present weather"] = evaluate(D, target, O[k])
        out[nm, k, "gauge totals"] = np.array(
            [
                score(G01[i, te], O[k][j][te]) if np.isfinite(G01[i, te]).sum() > 200 else (np.nan, np.nan)
                for j, i in enumerate(target)
            ]
        )
    print(
        nm,
        {
            (k, s): np.nanmean(out[nm, k, s], 0).round(4).tolist()
            for k in ("full", "LightGBM")
            for s in ("present weather", "gauge totals")
        },
        round(time.time() - t0),
        flush=True,
    )
pd.to_pickle(out, f"{CACHE}/res/totals_K{K}_r{rep}.pkl")
