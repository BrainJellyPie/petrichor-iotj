"""Rain of a reanalysis (operational analysis of the Climate Forecast System Version 2, about 0.2 degrees) at each station in 2022.  Arguments: months, e.g. 202201,202202"""

import os, sys, struct, time, urllib.request, numpy as np, pandas as pd, eccodes

W = os.environ["ADAGE_CACHE"]
os.makedirs(W + "/cfs", exist_ok=True)
B = "https://www.ncei.noaa.gov/thredds/fileServer/model-cfs_v2_anl_ts"
v = np.load(W + "/views.npz", allow_pickle=True)
lat, lon = v["cl"][:, 0], v["cl"][:, 1] % 360


def fetch(u, f, n=8_000_000):
    from multiprocessing.pool import ThreadPool

    L = int(
        urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=60).headers["Content-Length"]
    )

    def part(a):
        for k in range(5):
            try:
                d = urllib.request.urlopen(
                    urllib.request.Request(u, headers={"Range": f"bytes={a}-{min(a + n, L) - 1}"}),
                    timeout=120,
                ).read()
                assert len(d) == min(a + n, L) - a
                return d
            except Exception:
                time.sleep(1 + 2 * k)
        raise RuntimeError(u)

    with ThreadPool(10) as p, open(f, "wb") as o:
        for d in p.imap(part, range(0, L, n)):
            o.write(d)


def month(m):
    o = f"{W}/cfs/{m}.npz"
    if os.path.exists(o):
        return
    f = f'{os.environ.get("TMPDIR", "/tmp")}/prate{m}.grb2'
    t0 = time.time()
    fetch(f"{B}/{m[:4]}/{m}/prate.gdas.{m}.grib2", f)
    t1 = time.time()
    X, T = [], []
    ix = None
    with open(f, "rb") as fh:
        while True:
            h = eccodes.codes_grib_new_from_file(fh)
            if h is None:
                break
            if ix is None:
                la, lo = eccodes.codes_get_array(h, "distinctLatitudes"), eccodes.codes_get_array(
                    h, "distinctLongitudes"
                )
                la = (
                    np.sort(la)[::-1]
                    if eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees") > 0
                    else np.sort(la)
                )
                lo = np.sort(lo % 360)
                ix = np.array(
                    [
                        np.abs(la - a).argmin() * len(lo) + np.abs((lo - b + 180) % 360 - 180).argmin()
                        for a, b in zip(lat, lon)
                    ]
                )
            s = str(eccodes.codes_get(h, "stepRange")).split("-")
            if int(s[-1]) not in (3, 6):
                eccodes.codes_release(h)
                continue
            T.append(
                (
                    eccodes.codes_get(h, "dataDate"),
                    eccodes.codes_get(h, "dataTime") // 100,
                    int(s[0]),
                    int(s[-1]),
                )
            )
            X.append(eccodes.codes_get_values(h)[ix])
            eccodes.codes_release(h)
    os.remove(f)
    np.savez(o, X=np.array(X, np.float32), T=np.array(T))
    print(m, np.array(X).shape, round(t1 - t0), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    for m in sys.argv[1].split(","):
        month(m)
    print("DONE")
