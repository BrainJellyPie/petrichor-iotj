"""Forecast + detect for other warning horizons.  Arguments: h selection"""

import os, sys, time

hz, rep = int(sys.argv[1]), int(sys.argv[2])
C = os.environ["ADAGE_CACHE"]
os.environ["ADAGE_HZ"] = str(hz)
import numpy as np, torch, pandas as pd
from core import boost, score, logit
import baselines as bl, nets
from petri import small
from adages import XNAMES
from types import SimpleNamespace as NS

t0 = time.time()
K = 3
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
base = C if hz == 12 else f"{C}/hz{hz}"
dev = np.load(C + "/dev.npy")
g = np.random.default_rng(100 * K + rep).permutation(np.where(dev)[0])[:K]
target = np.where(~dev)[0]
ix = np.r_[g, target]
ng, nt = np.arange(K), np.arange(K, len(ix))
y = np.load(base + "/views.npz", allow_pickle=True)["y"][ix]
X = np.load(base + "/X.npy", mmap_mode="r")
ex = np.stack([np.asarray(X[i][:, [XNAMES.index(k) for k in ("T", "sinh", "cosh", "season")]]) for i in ix])
del X
H = np.load(C + "/hourly_state.npy", mmap_mode="r")[ix]
F = np.load(C + "/channels.npy", mmap_mode="r")[ix]
wet = np.load(C + "/wet_hourly.npy")[ix]
T, Td, P, ws, wd, cc, ce = [H[:, :, i] for i in range(7)]
dep = np.maximum(T - Td, 0)
lce = np.log(np.minimum(np.nan_to_num(ce, nan=7600.0), 7600) + 30)
n = H.shape[1]
T3 = bl.T3
hours = range(1, hz + 1) if hz <= 12 else range(2, hz + 1, 2)
o = []
for q in hours:
    a = np.clip(T3 + q, 0, n - 1)
    o += [dep[:, a], cc[:, a], lce[:, a], ws[:, a], T[:, a] - T[:, T3], P[:, a] - P[:, T3]]
A = np.stack(o, 2).astype(np.float32)
del o
d = y.shape[1]
h, te = slice(240, d // 2 - hz // 3), slice(d // 2, d - 1 - hz // 3)
fl = lambda a: a[ng][:, h].reshape(-1, a.shape[2])
B = np.concatenate([A, ex], 2)[ng]
RA = boost(B[:, h].reshape(-1, B.shape[2]), y[ng][:, h].reshape(-1), rep, **small(K))
sq = bl.Seq(None, F, wet, True, rep)
mu, sd = np.nanmean(A[nt][:, 240:2912], (0, 1)), np.nanstd(A[nt][:, 240:2912], (0, 1)) + 1e-6
Y = torch.tensor(np.clip((A - mu) / sd, -6, 6)).transpose(1, 2)
torch.manual_seed(rep)
r = np.random.default_rng(rep)
net = nets.TCN(sq.n, A.shape[2], c=48)
opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
st = 400
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=st, pct_start=0.25)
hi = 2920 - hz // 3 - 4
for k in range(st):
    i = r.choice(nt, 12)
    a = r.integers(240, hi - 480, 12)
    x = torch.stack([sq.F[q, :, 3 * k_ : 3 * k_ + 1440] for q, k_ in zip(i, a)])
    yy = torch.stack([Y[q, :, k_ : k_ + 480] for q, k_ in zip(i, a)])
    z = net(x)[:, :, ::3]
    m = torch.isfinite(yy)
    l = torch.nn.functional.smooth_l1_loss(z[m], yy[m])
    opt.zero_grad()
    l.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sch.step()
net.eval()
S = []
with torch.no_grad():
    for j in nt:
        a = net(sq.F[j : j + 1][:, :, sq.c :])[:, :, ::3].transpose(1, 2).numpy()[0] * sd + mu
        e = ex[j, sq.c // 3 : sq.c // 3 + len(a)]
        p = np.full(d, np.nan)
        p[sq.c // 3 : sq.c // 3 + len(a)] = logit(RA.predict(np.concatenate([a, e], 1).astype(np.float32)))
        S.append(score(y[j, te], p[te]))
S = np.array(S)
np.savez(f"{C}/res/hzforecast_{hz}_r{rep}.npz", S=S, g=g)
print(hz, rep, np.nanmean(S, 0).round(4), round(time.time() - t0), "DONE")
