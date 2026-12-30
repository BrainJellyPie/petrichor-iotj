"""One setting of the main experiment.  Arguments: K selection sky|basic [variant] [baselines|light]
sky: all instruments, basic: without a cloud sensor.  Variants: full, nonet (hindsight labels removed from the shared forecaster), simple (ten indicators only),
nomemory (without recent rain), hard (labels of 0 or 1), nosay (without sayings), noagree (without the agreement of the indicators), blind (rain records of the test stations erased).
baselines: all comparison methods, light: those without neural networks."""

import sys, time, pickle
from petri import *

K, rep, kit = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
var = sys.argv[4] if len(sys.argv) > 4 else "full"
withb = "baselines" in sys.argv or "light" in sys.argv
base = os.environ.get("ADAGE_BASE", CACHE)
t0 = time.time()
tag = f"{kit}_{var}_K{K}_r{rep}" + ("" if base == CACHE else "_" + os.path.basename(base))
D = Data(base)
assert (
    base == CACHE or (D.ids == np.load(CACHE + "/views.npz", allow_pickle=True)["ids"]).all()
), "other stations"
dev = np.load(CACHE + "/dev.npy")
A, target = np.where(dev)[0], np.where(~dev)[0]
g = np.random.default_rng(100 * K + rep).permutation(A)[:K]
te, h = D.test, D.hist
YT = D.y.copy()
if var == "blind":
    D.y[target] = np.nan  # the rain record of every test station is erased before anything is fitted
kw = {"nosay": dict(say=False), "nomemory": dict(past=False), "simple": dict(simple=True)}.get(var, {})
p = Petrichor(D, sky=kit == "sky", seed=rep, pool=A, nj=int(os.environ.get("OMP_NUM_THREADS", 2)), **kw).read(
    g, D.y, a=0.0 if var == "noagree" else None, need=target, both_years=rep == 0 and var == "full"
)
D_y = D.y
lab = (p.q > 0.5).astype(np.float32) if var == "hard" else None
O = p.run(target, rep, lab=lab, extras=var == "full", use_net=var != "nonet")
D.y = YT
tag = f"{kit}_{var}_K{K}_r{rep}" + ("" if base == CACHE else "_" + os.path.basename(base))
R = {k: evaluate(D, target, v) for k, v in O.items()}
R["detector"] = np.array([score(D.y[i, h], p.q[i, h]) for i in target])
G = {
    k: np.array(
        [
            (
                score(
                    np.where(np.isfinite(D.gz[i, te]), (D.gz[i, te] >= 0.25).astype(float), np.nan), v[j][te]
                )
                if np.isfinite(D.gz[i, te]).sum() > 200
                else (np.nan, np.nan)
            )
            for j, i in enumerate(target)
        ]
    )
    for k, v in O.items()
    if k == "full"
}
print(tag, {k: np.nanmean(v, 0).round(4).tolist() for k, v in R.items()}, round(time.time() - t0), flush=True)
if withb:
    import baselines as bl

    bl.torch.set_num_threads(p.nj)
    F, wet, H = (
        np.load(CACHE + "/channels.npy"),
        np.load(CACHE + "/wet_hourly.npy"),
        np.load(CACHE + "/hourly_state.npy"),
    )
    pa = None
    B = bl.all_baselines(
        D,
        p,
        g,
        target,
        F,
        wet,
        H,
        rep,
        kit == "sky",
        pa,
        log=lambda *a: print("   ", *a, file=sys.stderr, flush=True),
        light="light" in sys.argv,
    )
    if rep == 0:
        B.update(bl.rules(D, target)[0])
    for k, v in B.items():
        R[k] = evaluate(D, target, v)
        O[k] = v.astype(np.float32)
        G[k] = np.array(
            [
                (
                    score(
                        np.where(np.isfinite(D.gz[i, te]), (D.gz[i, te] >= 0.25).astype(float), np.nan),
                        v[j][te],
                    )
                    if np.isfinite(D.gz[i, te]).sum() > 200
                    else (np.nan, np.nan)
                )
                for j, i in enumerate(target)
            ]
        )
    print({k: np.nanmean(v, 0).round(4).tolist() for k, v in R.items()}, round(time.time() - t0), flush=True)
pd.to_pickle(dict(R=R, G=G, g=g, target=target, ids=D.ids[target]), f"{CACHE}/res/{tag}.pkl")
if var == "blind":
    a = np.load(f"{CACHE}/res/sky_full_K{K}_r{rep}_pred.npz")["full"].astype(np.float32)
    print(
        "erased test record: largest change of a warning", float(np.abs(sig(a) - sig(O["full"][:, te])).max())
    )
if var == "full" and rep == 0 and K in (0, 1, 3, 10, 94) and base == CACHE:
    np.savez_compressed(
        f"{CACHE}/res/{tag}_pred.npz",
        q=p.q.astype(np.float16),
        **{k.replace(" ", "_").replace(",", ""): v[:, te].astype(np.float16) for k, v in O.items()},
    )
if var == "full" and rep < 3 and K == 3 and base == CACHE:
    pickle.dump(
        dict(models=p.models, kept=p.kept, mu=p.mu, sd=p.sd, g=g, bw=p.bw, a=p.a),
        open(f"{CACHE}/res/{tag}_model.pkl", "wb"),
    )
