"""Training length of the neural networks: 1, 3 and 10 times the chosen number of steps.  Arguments: K selection"""

import sys, time
from petri import *
import baselines as bl, nets, torch

K, rep = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
v = np.load(CACHE + "/views.npz", allow_pickle=True)
y = v["y"]
dev = np.load(CACHE + "/dev.npy")
g0 = np.random.default_rng(100 * K + rep).permutation(np.where(dev)[0])[:K]
tg0 = np.where(~dev)[0]
ix = np.r_[g0, tg0]
g, tg = np.arange(K), np.arange(K, len(ix))
F = np.load(CACHE + "/channels.npy", mmap_mode="r")[ix]
wet = np.load(CACHE + "/wet_hourly.npy")[ix]
te = slice(2920, 5835)
y = y[ix]


class D0:
    pass


d = D0()
d.S, d.T = y.shape
d.y = y
d.hist, d.test = slice(240, 2916), te
sq = bl.Seq(d, F, wet, True, rep)
st = bl.steps_for(K)
out = {}
for nm, mk, kw in (
    ("TCN", lambda: nets.TCN(sq.n, 1), {}),
    ("GRU", lambda: bl.GRUNet(sq.n, 1), dict(bs=8, crop=960)),
    ("Patch transformer", lambda: bl.PatchFormer(sq.n, 1), dict(lr=1e-3)),
):
    for m in (1, 3, 10):
        o = sq.predict(sq.train(mk, g, steps=int(st * m), **kw), tg)
        out[nm, m] = np.array([score(y[i, te], o[j][te]) for j, i in enumerate(tg)])
        print(
            K,
            rep,
            nm,
            int(st * m),
            "steps",
            np.nanmean(out[nm, m], 0).round(4),
            round(time.time() - t0),
            flush=True,
        )
pd.to_pickle(out, f"{CACHE}/res/steps_K{K}_r{rep}.pkl")
print("DONE")
