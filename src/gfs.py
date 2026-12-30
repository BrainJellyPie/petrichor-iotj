"""Rain of the 12 h after each warning in the Global Forecast System (1 degree) at every station, January to November 2023.
The forecast for the warning at hour t started 24 d + 6 hours before t, where d is the age of the last received forecast in days.
Only the part of each GRIB2 file that holds the accumulated rain is downloaded.  Arguments: ages in days, e.g. 0 1 2 3 5 7
"""

import os, sys, struct, time, urllib.request, urllib.error, numpy as np, pandas as pd, eccodes
from concurrent.futures import ThreadPoolExecutor

W = os.environ["ADAGE_CACHE"]
BASE = "https://www.ncei.noaa.gov/thredds/fileServer/model-gfs-003-files"
v = np.load(W + "/views.npz", allow_pickle=True)
lat, lon = v["cl"][:, 0], v["cl"][:, 1] % 360


def part(u, a, b):
    """Bytes a to b of a remote file and the length of the file."""
    for k in range(4):
        try:
            r = urllib.request.urlopen(
                urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=90
            )
            return r.read(), int(r.headers["Content-Range"].split("/")[1])
        except urllib.error.HTTPError as e:
            if e.code in (404, 416):
                return None, 0
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return None, 0


def find(d):
    """First complete GRIB2 message with accumulated rain (template 8, category 1, parameter 8, from the start of the forecast)."""
    p = d.find(b"GRIB")
    while 0 <= p < len(d) - 200:
        n = struct.unpack(">Q", d[p + 8 : p + 16])[0]
        if d[p + 7] == 2 and 200 < n < 5_000_000:
            q, hit = p + 16, False
            if p + n <= len(d):
                while d[q : q + 4] != b"7777" and q < p + n:
                    length = struct.unpack(">I", d[q : q + 4])[0]
                    if d[q + 4] == 4:
                        hit = d[p + 6] == 0 and d[q + 9] == 1 and d[q + 10] == 8 and d[q + 22] == 1
                        hit = (
                            hit
                            and struct.unpack(">H", d[q + 7 : q + 9])[0] == 8
                            and struct.unpack(">I", d[q + 18 : q + 22])[0] == 0
                        )
                    q += length
                if hit:
                    return d[p : p + n]
                p = d.find(b"GRIB", p + n)
                continue
        p = d.find(b"GRIB", p + 4)


def one(a):
    """Rain since the start of the forecast at all stations: interpolated value and maximum of the four grid points around the station."""
    t, d, lead = a
    f = f"{W}/gfs/{t:%Y%m%d%H}_{d}_{lead:03d}.npy"
    if os.path.exists(f):
        return "ok"
    c = t - pd.Timedelta(hours=6 + 24 * d)
    u = f"{BASE}/{c:%Y%m}/{c:%Y%m%d}/gfs_3_{c:%Y%m%d}_{c:%H}00_{lead:03d}.grb2"
    _, n = part(u, 0, 15)
    if not n:
        return "missing"
    for lo, hi in ((0.792, 0.802), (0.78, 0.82), (0.70, 0.90)):
        x, _ = part(u, int(lo * n), int(hi * n))
        m = find(x) if x else None
        if m:
            break
    if not m:
        return "not found"
    h = eccodes.codes_new_from_message(m)
    x = eccodes.codes_get_values(h)
    grid, steps = (eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")), eccodes.codes_get(h, "stepRange")
    eccodes.codes_release(h)
    if grid != (360, 181) or steps != f"0-{lead}":
        return "other grid or period"
    x = x.reshape(181, 360)
    r = 90 - lat
    i, j = np.floor(r).astype(int).clip(0, 179), np.floor(lon).astype(int)
    a, b, j1, j = r - i, lon - j, (j + 1) % 360, j % 360
    c = x[i, j], x[i + 1, j], x[i, j1], x[i + 1, j1]
    mean = (1 - a) * (1 - b) * c[0] + a * (1 - b) * c[1] + (1 - a) * b * c[2] + a * b * c[3]
    np.save(f, np.stack([mean, np.maximum.reduce(c)]).astype(np.float32))
    return "ok"


if __name__ == "__main__":
    os.makedirs(W + "/gfs", exist_ok=True)
    os.makedirs(W + "/res", exist_ok=True)
    T = pd.date_range("2023-01-01", "2023-11-30 12:00", freq="12h")
    for d in map(int, sys.argv[1:]):
        leads = (6 + 24 * d, 18 + 24 * d)
        with ThreadPoolExecutor(10) as ex:
            r = list(ex.map(one, [(t, d, l) for t in T for l in leads]))
        X = np.full((len(T), 2, 2, len(lat)), np.nan, np.float32)
        for k, t in enumerate(T):
            for q, l in enumerate(leads):
                f = f"{W}/gfs/{t:%Y%m%d%H}_{d}_{l:03d}.npy"
                if os.path.exists(f):
                    X[k, q] = np.load(f)
        hours = T.values.astype("datetime64[h]").astype(int)
        np.savez(f"{W}/res/gfs_{d}.npz", X=X[:, 1] - X[:, 0], time=hours)
        print(
            "age",
            d,
            "files",
            pd.Series(r).value_counts().to_dict(),
            "complete times",
            int(np.isfinite(X).all((1, 2, 3)).sum()),
            flush=True,
        )
