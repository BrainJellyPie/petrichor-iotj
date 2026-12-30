"""Hourly rain of a satellite product (CMORPH climate data record, 0.25 degrees) at each station within 60 degrees of the equator in 2022."""

import os, io, time, urllib.request, urllib.error, numpy as np, pandas as pd, h5py
from multiprocessing.pool import ThreadPool
from threading import Lock

W = os.environ["ADAGE_CACHE"]
os.makedirs(W + "/cmorph", exist_ok=True)
B = "https://www.ncei.noaa.gov/data/cmorph-high-resolution-global-precipitation-estimates/access/hourly/0.25deg"
v = np.load(W + "/views.npz", allow_pickle=True)
lat, lon = v["cl"][:, 0], v["cl"][:, 1] % 360
L = Lock()
IX = {}


def one(t):
    u = f"{B}/{t:%Y/%m/%d}/CMORPH_V1.0_ADJ_0.25deg-HLY_{t:%Y%m%d%H}.nc"
    for k in range(4):
        try:
            d = urllib.request.urlopen(u, timeout=60).read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return np.full(len(lat), np.nan, np.float32)
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    else:
        return np.full(len(lat), np.nan, np.float32)
    with L, h5py.File(io.BytesIO(d), "r") as f:
        if not IX:
            la, lo = f["lat"][:], f["lon"][:] % 360
            IX["i"] = np.array([np.abs(la - a).argmin() for a in lat])
            IX["j"] = np.array([np.abs((lo - b + 180) % 360 - 180).argmin() for b in lon])
            IX["out"] = np.abs(lat) > 60
        c = f["cmorph"]
        x = c[0].astype(np.float32)
        fv = c.attrs.get("_FillValue")
        x[x == (fv[0] if fv is not None and np.ndim(fv) else fv)] = np.nan
        x = x * float(np.ravel(c.attrs.get("scale_factor", 1))[0]) + float(
            np.ravel(c.attrs.get("add_offset", 0))[0]
        )
        x[x < 0] = np.nan
    x = x if x.shape[0] < x.shape[1] else x.T
    r = x[IX["i"], IX["j"]]
    r[IX["out"]] = np.nan
    return r


if __name__ == "__main__":
    t0 = time.time()
    for m in pd.period_range("2022-01", "2022-12", freq="M"):
        o = f"{W}/cmorph/{m}.npz"
        if os.path.exists(o):
            continue
        T = pd.date_range(m.start_time, m.end_time, freq="h")
        with ThreadPool(20) as p:
            X = np.stack(p.map(one, T))
        np.savez(o, X=X, T=T.values.astype("datetime64[h]").astype(int))
        print(m, X.shape, np.isfinite(X).mean().round(3), round(time.time() - t0), flush=True)
    print("DONE")
