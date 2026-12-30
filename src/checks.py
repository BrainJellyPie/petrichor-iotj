"""Two checks of the supplementary material.  twolabels: the last two training labels of each station are left out.
nocloudindex: a station without a cloud sensor whose climate indices do not contain the mean cloud cover.  Arguments: twolabels|nocloudindex K selection
"""

import sys
from petri import *
from build import WSKY

what, K, rep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
sky = what == "twolabels"
if sky:
    D.hist = slice(240, D.hist.stop - 2)
else:
    D.cl = np.delete(D.cl, 13, 1)


class Again(Petrichor):
    """The agreement of the indicators is computed again, since it depends on the changed input."""

    def agreement(s):
        d, a = s.d, s.pool
        V = d.V[a][:, s.h] if s.sky else d.V[a][:, s.h][:, :, ~WSKY]
        i3 = [0, 4, 6] if s.sky else [1, 3]
        z, s.trust = em(V, sig(1.2 * V[:, :, i3].sum(2) - 1.5), kernel(d.cl[a]), temper=0.7)
        s.em = sig(z)
        Y = np.full((d.S, d.T), np.nan, np.float32)
        Y[a, s.h] = s.em
        return s._train(s.bi, a, Y, 200, 0), s._train(s.bc, a, Y, 200, 1)


p = Again(D, sky=sky, seed=rep, pool=A, nj=int(os.environ.get("OMP_NUM_THREADS", 1))).read(
    g, D.y, need=target, both_years=False
)
R = {k: evaluate(D, target, v) for k, v in p.run(target, rep, extras=False).items()}
pd.to_pickle(R, f"{CACHE}/res/check_{what}_K{K}_r{rep}.pkl")
old = pd.read_pickle(f"{CACHE}/res/{'sky' if sky else 'basic'}_full_K{K}_r{rep}.pkl")["R"]
print(
    what,
    K,
    rep,
    "AUROC",
    (100 * np.nanmean(R["full"][:, 0])).round(2),
    "main experiment",
    (100 * np.nanmean(old["full"][:, 0])).round(2),
)
