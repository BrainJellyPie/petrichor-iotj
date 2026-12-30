"""Chronos-Bolt + detect: a detector trained with the gauge stations is applied to the forecasts of chronos_air.py.  The scores refer to the 6 h grid of these forecasts
and are added to the result files of main.py."""

import glob, re
from petri import *
import baselines as bl
from adages import XNAMES

D = Data()
dev = np.load(CACHE + "/dev.npy")
target = np.where(~dev)[0]
h = D.hist
z = np.load(CACHE + "/chronos_test.npz")
assert (z["ids"] == target).all()
pa = z["air"].astype(np.float32)
A = bl.air(np.load(CACHE + "/hourly_state.npy"))
ex = D.X[:, :, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]
fl = lambda B, ix: B[ix][:, h].reshape(-1, B.shape[2])
out = {}
for p in sorted(glob.glob(CACHE + "/res/sky_full_K*_r[0-9].pkl")):
    r = pd.read_pickle(p)
    if "LightGBM" not in r["R"]:
        continue
    K, rep = map(int, re.search(r"K(\d+)_r(\d)", p).groups())
    g = r["g"]
    R = boost(fl(np.concatenate([A, ex], 2), g), D.y[g][:, h].reshape(-1), rep, **small(K))
    P = np.stack(
        [logit(R.predict(np.concatenate([pa[j], ex[i]], 1).astype(np.float32))) for j, i in enumerate(target)]
    )
    P[:, ~np.isfinite(pa[0, :, 0])] = np.nan
    out[(K, rep)] = evaluate(D, target, P)
    print(K, rep, np.nanmean(out[(K, rep)], 0).round(4), flush=True)
for (K, rep), a in out.items():
    p = f"{CACHE}/res/sky_full_K{K}_r{rep}.pkl"
    r = pd.read_pickle(p)
    r["R"]["Chronos-Bolt + detect"] = a
    pd.to_pickle(r, p)
