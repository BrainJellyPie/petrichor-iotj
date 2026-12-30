"""The two years exchange their roles: 2023 is the archive, and the warnings are scored in 2022.  Arguments: K selection"""

import sys, time, types
from petri import *
import baselines as bl, nets, torch

K, rep = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
H = D.H
D.hist, D.test = slice(H, D.T - 1 - 4), slice(
    240, H - 4
)  # the last 12 h before the archive begins are not scored


class P2(Petrichor):
    def agreement(s):
        d, a = s.d, s.pool
        V = d.V[a][:, s.h]
        q0 = sig(1.2 * V[:, :, [0, 4, 6]].sum(2) - 1.5)
        z, s.trust = em(V, q0, kernel(d.cl[a]), temper=0.7)
        s.em = sig(z)
        Y = np.full((d.S, d.T), np.nan, np.float32)
        Y[a, s.h] = s.em
        return s._train(s.bi, a, Y, 200, 0), s._train(s.bc, a, Y, 200, 1)


torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
p = P2(D, seed=rep, pool=A, nj=int(os.environ.get("OMP_NUM_THREADS", 1))).read(g, D.y, need=target)
print("read", round(time.time() - t0), flush=True)
O = p.run(target, rep)
R = {k: evaluate(D, target, v) for k, v in O.items()}
R["detector"] = np.array([score(D.y[i, D.hist], p.q[i, D.hist]) for i in target])
print({k: np.nanmean(v, 0).round(4).tolist() for k, v in R.items()}, round(time.time() - t0), flush=True)
pd.to_pickle(dict(R=R, g=g, target=target), f"{CACHE}/res/otheryear_K{K}_r{rep}.pkl")
B = bl.all_baselines(D, p, g, target, None, None, None, rep, light=True, log=lambda *a: None)
F, wet, Hs = (
    np.load(CACHE + "/channels.npy"),
    np.load(CACHE + "/wet_hourly.npy"),
    np.load(CACHE + "/hourly_state.npy"),
)
sq = bl.Seq(D, F, wet, True, rep)
sq.a, sq.b, sq.c = 8760, 17496, 480
tcn = sq.train(lambda: nets.TCN(sq.n, 1), g, steps=bl.steps_for(K))
B["TCN"] = sq.predict(tcn, target)
from adages import XNAMES

A_ = bl.air(Hs)
ex = D.X[:, :, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]
fl = lambda a, ix: a[ix][:, D.hist].reshape(-1, *a.shape[2:])
RA = boost(fl(np.concatenate([A_, ex], 2), g), fl(D.y, g), rep, **small(K))
lo, hi = H, D.T - 8
mu, sd = np.nanmean(A_[target][:, lo:hi], (0, 1)), np.nanstd(A_[target][:, lo:hi], (0, 1)) + 1e-6
Y = torch.tensor(np.clip((A_ - mu) / sd, -6, 6)).transpose(1, 2)
torch.manual_seed(rep)
r = np.random.default_rng(rep)
net = nets.TCN(sq.n, 72, c=48)
o = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
st = 400
sch = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=st, pct_start=0.25)
for _ in range(st):
    i = r.choice(target, 12)
    a = r.integers(lo, hi - 480, 12)
    x = torch.stack([sq.F[q, :, 3 * k : 3 * k + 1440] for q, k in zip(i, a)])
    y = torch.stack([Y[q, :, k : k + 480] for q, k in zip(i, a)])
    z = net(x)[:, :, ::3]
    m = torch.isfinite(y)
    l = torch.nn.functional.smooth_l1_loss(z[m], y[m])
    o.zero_grad()
    l.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    o.step()
    sch.step()
net.eval()
with torch.no_grad():
    Ah = (
        np.concatenate(
            [
                net(sq.F[target[i : i + 8]][:, :, sq.c : 9000])[:, :, ::3].transpose(1, 2).numpy()
                for i in range(0, len(target), 8)
            ]
        )
        * sd
        + mu
    )
P = np.full((len(target), D.T), np.nan)
for j, i in enumerate(target):
    P[j, sq.c // 3 : sq.c // 3 + Ah.shape[1]] = logit(
        RA.predict(np.concatenate([Ah[j], ex[i, sq.c // 3 : sq.c // 3 + Ah.shape[1]]], 1).astype(np.float32))
    )
B["Forecast + detect"] = P
for k, v in B.items():
    R[k] = evaluate(D, target, v)
print({k: np.nanmean(v, 0).round(4).tolist() for k, v in R.items()}, round(time.time() - t0), flush=True)
pd.to_pickle(dict(R=R, g=g, target=target), f"{CACHE}/res/otheryear_K{K}_r{rep}.pkl")
