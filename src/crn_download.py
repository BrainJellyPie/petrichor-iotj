"""Download the hourly files of the U.S. Climate Reference Network for 2022 and 2023."""

import os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

W = os.environ["ADAGE_CACHE"] + "/crn"
BASE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/"


def get(a):
    y, f = a
    p = f"{W}/{f}"
    if os.path.exists(p) and os.path.getsize(p) > 1000:
        return True
    for k in range(4):
        try:
            b = urllib.request.urlopen(f"{BASE}{y}/{f}", timeout=120).read()
            open(p, "wb").write(b)
            return True
        except Exception:
            time.sleep(2 + 3 * k)
    return False


if __name__ == "__main__":
    os.makedirs(W, exist_ok=True)
    F = []
    for y in (2022, 2023):
        h = urllib.request.urlopen(f"{BASE}{y}/", timeout=60).read().decode()
        F += [(y, f) for f in sorted(set(re.findall(r'href="(CRNH0203-\d+-[^"]+\.txt)"', h)))]
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(get, F))
    print(sum(ok), "of", len(F), "files")
