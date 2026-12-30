"""Past rain from a reanalysis or a satellite product as labels for 2022, alone or together with the detector.  Arguments: K selection [basic]"""

import sys, time
from petri import *

K, rep = int(sys.argv[1]), int(sys.argv[2])
sky = "basic" not in sys.argv
t0 = time.time()
D = Data()
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
g = np.random.default_rng(100 * K + rep).permutation(A)[:K] if K else np.array([], int)
nj = int(os.environ.get("OMP_NUM_THREADS", 1))
h = D.hist
p = Petrichor(D, sky=sky, seed=rep, pool=A, nj=nj).read(g, D.y, need=target, both_years=False)
D.B = D.V = None
print("detector", round(time.time() - t0), flush=True)
H = 8760 + 24
S = D.S
T0 = np.datetime64("2022-01-01T00", "h").astype(int)
hourly = {}
x = np.full((H, S), np.nan, np.float32)  # x[k]: rain that fell in the hour ending at hour k (mm)
for m in range(1, 13):
    z = np.load(f"{CACHE}/cfs/2022{m:02d}.npz")
    acc = {}  # the files hold mean rates since the start of each six-hourly cycle
    for v, (d, hh, a, b) in zip(z["X"], z["T"]):
        k = int(np.datetime64(f"{str(d)[:4]}-{str(d)[4:6]}-{str(d)[6:]}T{hh:02d}", "h").astype(int)) - T0
        if b > 0 and a == 0:
            acc[k, b] = v * 3600 * b
    for (k, b), v in acc.items():
        if b in (3, 6) and (b == 3 or (k, 3) in acc) and 0 <= k + b < H:
            x[k + b - 2 : k + b + 1] = np.maximum(v - (acc[k, 3] if b == 6 else 0), 0) / 3
hourly["reanalysis"] = x
x = np.full((H, S), np.nan, np.float32)
for m in range(1, 13):
    z = np.load(f"{CACHE}/cmorph/2022-{m:02d}.npz")
    x[z["T"] - T0 + 1] = z["X"]
hourly["satellite"] = x
lt = lambda a: np.log(a + 0.05)
lab, info = {"hindsight": p.q.copy()}, {}
zq = logit(p.q)
for nm, x in hourly.items():
    t = np.arange(D.T) * 3
    W = np.full((S, D.T, 12), np.nan, np.float32)
    ok = t + 12 < H
    for o in range(1, 13):
        W[:, ok, o - 1] = x[t[ok] + o].T
    n = np.isfinite(W).sum(2)
    tot = np.where(n >= 9, np.nansum(W, 2), np.nan)
    mx = np.where(n >= 9, np.nanmax(np.where(np.isfinite(W), W, 0), 2), np.nan)
    F = np.stack([(lt(tot) + 1.5) / 1.5, (lt(mx) + 2) / 1.5, (tot > 0.1).astype(float)], 2)
    C_ = g if K else A
    yd = np.concatenate([D.y[i, h] for i in C_])
    Fd = np.concatenate([F[i, h] for i in C_])
    f = np.isfinite(yd) & np.isfinite(Fd).all(1)
    w = blr(Fd[f], yd[f].astype(float), np.zeros(3), 1.0, 30)
    G = (F @ w[:-1] + w[-1]).astype(np.float32)
    G[~np.isfinite(tot)] = np.nan
    info[nm] = G
    lab[nm] = sig(G).astype(np.float32)
    lab[nm + " + detector"] = np.where(np.isfinite(G), sig(0.5 * zq + 0.5 * G), p.q).astype(np.float32)
out = {}
for k, l in lab.items():
    O = p.run(target, rep, lab=l, extras=False)
    out[k] = dict(
        label=np.array(
            [score(D.y[i, h], l[i, h])[0] if np.isfinite(l[i, h]).sum() > 200 else np.nan for i in target]
        ),
        warning=evaluate(D, target, O["full"]),
    )
    s = np.isfinite(info["satellite"][target][:, h]).mean(1) > 0.5
    print(
        k,
        "labels",
        np.nanmean(out[k]["label"]).round(4),
        "warning",
        np.nanmean(out[k]["warning"], 0).round(4),
        "| within 60 deg",
        int(s.sum()),
        np.nanmean(out[k]["label"][s]).round(4),
        np.nanmean(out[k]["warning"][s], 0).round(4),
        round(time.time() - t0),
        flush=True,
    )
pd.to_pickle(
    dict(out=out, sat=s, target=target, g=g),
    f'{CACHE}/res/labelsource_{"sky" if sky else "basic"}_K{K}_r{rep}.pkl',
)
print("DONE")
