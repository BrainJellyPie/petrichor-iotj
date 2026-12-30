"""Forecasts of the air of the next 12 h by the pretrained model Chronos-Bolt for the test year.  Arguments: dev|test"""

import sys, time, numpy as np, torch
from core import *
from baselines import T3

torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 2)))
if __name__ == "__main__":
    from chronos import BaseChronosPipeline

    which = sys.argv[1]
    H = np.load(CACHE + "/hourly_state.npy")
    dev = np.load(CACHE + "/dev.npy")
    ix = np.where(dev if which == "dev" else ~dev)[0]
    H = H[ix]
    S, N, _ = H.shape
    if which == "dev":
        ix = ix[::8]
        H = H[::8]
        S = len(H)
    T, Td, P, ws, wd, cc, ce = [H[:, :, i] for i in range(7)]
    ch = np.stack(
        [T, np.maximum(T - Td, 0), P, ws, cc, np.log(np.minimum(np.nan_to_num(ce, nan=7600.0), 7600) + 30)], 1
    )
    for c in range(6):
        m = np.nanmean(ch[:, c], 1, keepdims=True)
        ch[:, c] = np.where(np.isfinite(ch[:, c]), ch[:, c], m)
    pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-tiny", device_map="cpu", dtype=torch.float32
    )
    steps = np.arange(2920, 5835, 2)
    C = 168
    out = np.full((S, 5840, 72), np.nan, np.float32)
    t0 = time.time()
    qi = pipe.quantiles.index(0.5) if hasattr(pipe, "quantiles") else 4
    x = torch.tensor(ch, dtype=torch.float32)
    for s in range(S):
        w = (
            x[s].unfold(1, C, 1)[:, T3[steps] - C + 1].reshape(-1, C)
        )  # [6 * n, C], the window ends at the present hour
        with torch.no_grad():
            f = torch.cat(
                [pipe.predict(w[i : i + 4096], prediction_length=12)[:, qi] for i in range(0, len(w), 4096)]
            )
        f = f.reshape(6, len(steps), 12).numpy()
        now = ch[s][:, T3[steps]]
        o = []
        for q in range(12):
            o += [
                np.maximum(f[1, :, q], 0),
                np.clip(f[4, :, q], 0, 8),
                f[5, :, q],
                np.maximum(f[3, :, q], 0),
                f[0, :, q] - now[0],
                f[2, :, q] - now[2],
            ]
        out[s, steps] = np.stack(o, 1)
        if s % 10 == 0:
            print(s, round(time.time() - t0), flush=True)
    np.savez(f"{CACHE}/chronos_{which}.npz", air=out.astype(np.float16), ids=ix)
    print("saved")
