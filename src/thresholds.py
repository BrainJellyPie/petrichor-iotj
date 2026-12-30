"""Detector for K = 0 with other thresholds of the ten indicators and with other label models instead of expectation-maximization."""

import sys, time
from petri import *
import baselines as bl

t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
h, te = D.hist, D.test
aux = pd.read_pickle(CACHE + "/aux.pkl")
stn = np.array([aux[i]["sd"][1] for i in D.ids])[A]
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
C = D.B[A][:, h][:, :, :10].astype(float)
lo = -1000 * C[:, :, 6]
c = -C[:, :, 2] * stn[:, None]


def votes(f):
    """f: 20 factors, one for each limit."""
    a, b, e, r, tro, s, rn, mo = (
        C[:, :, 0],
        -C[:, :, 1],
        C[:, :, 3],
        C[:, :, 4],
        C[:, :, 5],
        C[:, :, 7],
        -C[:, :, 8],
        C[:, :, 9],
    )
    P = [
        (a >= max(1, round(2 * f[0])), a == 0),
        (b < -0.6 * f[1], b > 0.4 * f[2]),
        (c < -1.5 * f[3], c > 1.5 * f[4]),
        (e >= 8 - f[5], e <= 3.5 * f[6]),
        (r >= 100 - 5 * f[7], r < 100 - 20 * f[8]),
        (tro > 0.5 * f[9], tro < -5 * f[10]),
        (lo < 600 * f[11], lo >= min(3000, 3000 * f[12]) - 1e-3),
        (s >= 1.5 * f[13], s <= 0),
        (rn < -0.6 * f[14], rn > 0.6 * f[15]),
        (mo > 3 * f[16], mo < 0.3 * f[17]),
    ]
    V = np.zeros((*a.shape, 10), np.int8)
    for k, (w, d) in enumerate(P):
        V[:, :, k][w] = 1
        V[:, :, k][d] = -1
    return V


K_ = kernel(D.cl[A])
Bt = D.B[target][:, h]
Yt = D.y[target][:, h]


def student(q):
    m = boost(D.B[A][:, h][:, ::2].reshape(-1, 163), q[:, ::2].reshape(-1), 0, **small(200, n_jobs=nj))
    z = m.predict(Bt.reshape(-1, 163)).reshape(Yt.shape)
    return np.nanmean([score(Yt[j], z[j])[0] for j in range(len(target))])


def emq(V):
    z, _ = em(V, sig(1.2 * V[:, :, [0, 4, 6]].sum(2) - 1.5), K_, temper=0.7)
    return sig(z).astype(np.float32)


V0 = votes(np.ones(18))
agr = (V0 == D.V[A][:, h]).mean((0, 1))
print("votes reproduced", agr.round(4), flush=True)
out = {}
out["EM"] = student(emq(V0))
print("EM", out["EM"].round(4), round(time.time() - t0), flush=True)
F = V0.reshape(-1, 10).astype(np.float32)[::3]
for nm, w in (("majority", np.ones(10)), ("Snorkel", bl.metal(F)), ("FlyingSquid", bl.squid(F))):
    s = V0 @ w
    b = np.log(0.28 / 0.72)
    q = sig(s * (1 if nm != "majority" else 1.2) + b).astype(np.float32)
    out[nm] = student(q)
    print(nm, out[nm].round(4), round(time.time() - t0), flush=True)
r = np.random.default_rng(0)
for k in range(8):
    f = r.uniform(0.7, 1.3, 18)
    out[f"limits {k}"] = student(emq(votes(f)))
    print("limits changed by up to 30%", k, out[f"limits {k}"].round(4), round(time.time() - t0), flush=True)
pd.to_pickle(out, CACHE + "/res/thresholds.pkl")
print("DONE")
