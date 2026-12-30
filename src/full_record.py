"""A station that also uses its own rain record for the inputs that describe recent rain.  Arguments: K selection"""

import sys, time
from petri import *

K, rep = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
h, te = D.hist, D.test
g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
p = Petrichor(D, seed=rep, pool=A, nj=int(os.environ.get("OMP_NUM_THREADS", 1))).read(
    g, D.y, need=target, both_years=False
)
r = np.random.default_rng(1000 + rep)
fo = r.permutation(len(target)) % 3
S = np.zeros((len(target), 3))
for f in range(3):
    tg, net = target[fo == f], target[fo != f]
    m, b = p.network(net, tg)
    pas = p.climate_prior(net, r)
    for j, i, bi in zip(np.where(fo == f)[0], tg, b):
        z = np.where(np.isfinite(D.y[i]), logit(np.clip(D.y[i], 0.05, 0.95)), 0).astype(np.float32)
        Mt = p.shifts(z)
        b2 = logit(m.predict(np.concatenate([D.X[i][:, p.xi], D.G[i][:, p.gi], Mt], 1)))
        m0, lam = p.start(pas, D.cl[i])
        for q, (F, l) in enumerate(
            (
                (p.basis(i, bi), p.q[i, h]),
                (p.basis(i, bi), D.y[i, h]),
                (p.basis_of(b2, D.X[i], D.G[i], Mt), D.y[i, h]),
            )
        ):
            w = p.update(F[h], l, m0, lam)
            S[j, q] = score(D.y[i, te], (F @ w[:-1] + w[-1])[te])[0]
    print(f, np.nanmean(S[fo <= f], 0).round(4), round(time.time() - t0), flush=True)
np.savez(f"{CACHE}/res/fullrecord_K{K}_r{rep}.npz", S=S)
print("hindsight, record as labels, record as labels and recent rain", np.nanmean(S, 0).round(4), "DONE")
