"""More random selections of the gauge stations for PETRICHOR and the alternatives that do not use neural networks for the gauge stations.  Arguments: K first last"""

import sys, time
from petri import *
import baselines as bl, torch
from adages import XNAMES

K, a_, b_ = map(int, sys.argv[1:4])
t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
h, te = D.hist, D.test
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
torch.set_num_threads(nj)
Hs = np.load(CACHE + "/hourly_state.npy")
A_ = bl.air(Hs)
del Hs
ex = D.X[:, :, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]
f = CACHE + "/res/airfc_sel.npy"
if not os.path.exists(f):
    F, wet = np.load(CACHE + "/channels.npy"), np.load(CACHE + "/wet_hourly.npy")
    sq = bl.Seq(D, F, wet, True, 0)
    net, mu, sd = bl.forecaster(sq, A_, target)
    with torch.no_grad():
        Ah = (
            np.concatenate(
                [
                    net(sq.F[target[i : i + 16]][:, :, sq.c :])[:, :, ::3].transpose(1, 2).numpy()
                    for i in range(0, len(target), 16)
                ]
            )
            * sd
            + mu
        )
    np.save(f + f".{K}.npy", Ah.astype(np.float32))
    os.replace(f + f".{K}.npy", f)
    del F, wet, sq
Ah = np.load(f)
s0 = (8760 - 240) // 3
print("ready", round(time.time() - t0), flush=True)
for rep in range(a_, b_ + 1):
    o = f"{CACHE}/res/sel_K{K}_r{rep}.pkl"
    if os.path.exists(o):
        continue
    g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
    p = Petrichor(D, seed=rep, pool=A, nj=nj).read(g, D.y, need=target, both_years=False)
    O = p.run(target, rep, extras=False)
    O = {"full": O["full"], "first day": O["first day"]}
    O.update(bl.all_baselines(D, p, g, target, None, None, None, rep, True, light=True, log=lambda *q: None))
    RA = boost(
        np.concatenate([A_[g][:, h], ex[g][:, h]], 2).reshape(-1, 76),
        D.y[g][:, h].reshape(-1),
        rep,
        **small(K),
    )
    P = np.full((len(target), D.T), np.nan)
    L = Ah.shape[1]
    for j, i in enumerate(target):
        P[j, s0 : s0 + L] = logit(
            RA.predict(np.concatenate([Ah[j], ex[i, s0 : s0 + L]], 1).astype(np.float32))
        )
    O["Forecast + detect"] = P
    R = {k: evaluate(D, target, v) for k, v in O.items()}
    pd.to_pickle(dict(R=R, g=g), o)
    print(
        K,
        rep,
        {k: np.nanmean(v, 0).round(4).tolist() for k, v in R.items()},
        round(time.time() - t0),
        flush=True,
    )
print("DONE")
