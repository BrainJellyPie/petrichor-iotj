"""Download the reports of the Integrated Surface Database and convert them to one hourly table per station.  The raw files are deleted after the conversion.
Arguments: a CSV file with a column id (default: the 284 stations in config/stations.csv)"""

import gzip, os, re, sys, time, urllib.request, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor

CACHE = os.environ["ADAGE_CACHE"]
RAW = CACHE + "/isd"
HR = CACHE + "/hourly"
URL = "https://www.ncei.noaa.gov/pub/data/noaa/{y}/{i}-{y}.gz"


def fetch(a):
    i, y = a
    p = f"{RAW}/{i}-{y}.gz"
    if os.path.exists(p):
        return 0
    for k in range(3):
        try:
            b = urllib.request.urlopen(URL.format(y=y, i=i), timeout=120).read()
            open(p + ".part", "wb").write(b)
            os.replace(p + ".part", p)
            return len(b)
        except Exception as e:
            err = e
            time.sleep(1 + k)
    return f"{i} {y} {err!r}"[:160]


num = lambda s, miss, k=1.0: np.nan if s in miss else float(s) / k
G = {
    k: re.compile(p)
    for k, p in dict(
        AA=r"AA[1-4](\d\d)(\d{4})(.)(.)",
        MW=r"MW[1-7](\d\d)(.)",
        AW=r"AW[1-4](\d\d)(.)",
        AU=r"AU[1-9](\d)(\d)(\d\d)(\d)(\d)(\d)(.)",
        GF=r"GF1(\d\d)(\d\d)",
        GA=r"GA[1-6](\d\d)(.)([+-]\d{5})(.)",
        GD=r"GD[1-6](\d)(\d\d)(.)([+-]\d{5})(.)",
        MA=r"MA1(\d{5})(.)(\d{5})(.)",
    ).items()
}
WET_MW = (
    set(range(58, 60))
    | set(range(60, 76))
    | {77, 79}
    | set(range(80, 100))
    | {21, 22, 23, 24, 25, 26, 27, 54, 55, 56, 57}
)
WET_AW = (
    {21, 23, 24, 25, 41, 42, 43, 44, 45, 46, 47, 48, 57, 58}
    | set(range(60, 69))
    | set(range(70, 79))
    | set(range(80, 90))
    | {92, 93, 95, 96}
)
DRZ_MW, DRZ_AW = {20, 50, 51, 52, 53}, {22, 40, 50, 51, 52, 53, 54, 55, 56}


def parse_line(s):
    t = s[15:27]
    rt = s[41:46]
    wd = num(s[60:63], ("999",))
    ws = num(s[65:69], ("9999",), 10)
    ce = num(s[70:75], ("99999",))
    T = num(s[87:92], ("+9999",), 10)
    Td = num(s[93:98], ("+9999",), 10)
    slp = num(s[99:104], ("99999",), 10)
    if s[92] in "37":
        T = np.nan
    if s[98] in "37":
        Td = np.nan
    if s[104] in "37":
        slp = np.nan
    if s[69] in "37":
        ws = np.nan
    j = s.find("ADD", 105)
    add = ""
    if j >= 0:
        add = s[j + 3 :]
        k = min([q for q in (add.find("REM"), add.find("EQD"), add.find("QNN")) if q >= 0] or [len(add)])
        rem = add[k:]
        add = add[:k]
    cc = np.nan
    m = G["GF"].search(add)
    if m:
        v = int(m[1])
        cc = min(v, 8) if v <= 10 else np.nan
    lay = [int(a[0]) for a in G["GA"].findall(add) if int(a[0]) <= 10]
    if np.isnan(cc) and lay:
        cc = min(8, max(lay))
    gd = [int(a[0]) for a in G["GD"].findall(add) if int(a[0]) <= 6]
    if gd and np.isnan(cc):
        cc = {0: 0, 1: 2, 2: 4, 3: 7, 4: 8, 5: 8, 6: 8}[max(gd)]
    alt = np.nan
    m = G["MA"].search(add)
    if m:
        alt = np.nan if m[1] == "99999" else int(m[1]) / 10
        sp = np.nan if m[3] == "99999" else int(m[3]) / 10
    else:
        sp = np.nan
    wet = drz = pw = 0
    for a in G["MW"].findall(add):
        pw = 1
        c = int(a[0])
        wet |= c in WET_MW
        drz |= c in DRZ_MW
    for a in G["AW"].findall(add):
        pw = 1
        c = int(a[0])
        wet |= c in WET_AW
        drz |= c in DRZ_AW
    for a in G["AU"].findall(add):
        pw = 1
        c = int(a[2])
        wet |= c in (2, 3, 4, 5, 6, 7, 8)
        drz |= c == 1
    aa = [
        (int(a[0]), int(a[1]) / 10)
        for a in G["AA"].findall(add)
        if a[1] != "9999" and a[0] != "99" and a[3] not in "37"
    ]
    return t, rt, wd, ws, ce, T, Td, slp, alt, sp, cc, wet, drz, pw, aa


def station(args):
    i, years = args
    out = f"{HR}/{i}.parquet"
    if os.path.exists(out):
        return i, "ok"
    rows, AA = [], []
    try:
        for y in years:
            with gzip.open(f"{RAW}/{i}-{y}.gz", "rt", encoding="latin1") as f:
                for s in f:
                    if len(s) < 106:
                        continue
                    r = parse_line(s.rstrip("\n"))
                    if r[1].strip() in ("SOD", "SOM", "PCP15", "PCP60", "SY-MT") and r[1].strip() != "SY-MT":
                        continue
                    rows.append(r[:-1])
                    AA += [(r[0], p, d) for p, d in r[-1]]
    except Exception as e:
        return i, repr(e)[:80]
    d = pd.DataFrame(
        rows, columns=["t", "rt", "wd", "ws", "ce", "T", "Td", "slp", "alt", "sp", "cc", "wet", "drz", "pw"]
    )
    d["t"] = pd.to_datetime(d.t, format="%Y%m%d%H%M", errors="coerce")
    d = d[d.t.notna()].sort_values("t")
    ix = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    hr = d.t.dt.ceil("h")
    d["off"] = hr - d.t
    d["h"] = hr  # state on the hour = latest report of the hour that has just ended
    near = d.sort_values(["h", "off"])
    o = pd.DataFrame(index=ix)
    for c in ("T", "Td", "slp", "alt", "sp", "ce", "cc", "ws"):
        o[c] = near[near[c].notna()].groupby("h")[c].first().reindex(ix)
    w = near[near.ws.notna()].groupby("h").first().reindex(ix)
    o["wd"] = np.where((w.ws > 0) & w.wd.notna(), w.wd, np.nan)
    o["ws"] = w.ws
    up = d.t.dt.ceil("h")
    g = d.assign(u=up).groupby("u")
    o["wet"] = g.wet.max().reindex(ix)
    o["drz"] = g.drz.max().reindex(ix)
    o["nrep"] = g.size().reindex(ix).fillna(0)
    o["npw"] = g.pw.sum().reindex(ix).fillna(0)
    a = pd.DataFrame(AA, columns=["t", "p", "d"])
    a["t"] = pd.to_datetime(a.t, format="%Y%m%d%H%M", errors="coerce")
    a = a[a.t.notna()]
    a["h"] = a.t.dt.round("h")
    for p in (1, 3, 6, 12, 24):
        o[f"r{p}"] = a[a.p == p].groupby("h").d.max().reindex(ix)
    o.index.name = "time"
    o = o.astype(np.float32)
    o["id"] = i
    o.reset_index().to_parquet(out)
    return i, "ok"


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(HR, exist_ok=True)
    from multiprocessing import Pool

    lst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "stations.csv")
    lst = sys.argv[1] if len(sys.argv) > 1 else lst
    if not os.path.exists(lst):
        sys.exit(f"{lst} is missing.  Run src/prepare_stations.py first.")
    ids = pd.read_csv(lst).id.tolist()
    years = (2022, 2023)
    t0 = time.time()
    CH = 40
    for c in range(0, len(ids), CH):
        part = ids[c : c + CH]
        with ThreadPoolExecutor(6) as ex:
            R = list(
                ex.map(
                    fetch, [(i, y) for i in part for y in years if not os.path.exists(f"{HR}/{i}.parquet")]
                )
            )
        bad = [r for r in R if isinstance(r, str)]
        with Pool(2) as p:
            Q = p.map(station, [(i, years) for i in part])
        bad += [q for q in Q if q[1] != "ok"]
        print(c + len(part), round(time.time() - t0), "s", bad[:4], flush=True)
        for i in part:
            for y in years:
                if os.path.exists(f"{HR}/{i}.parquet") and os.path.exists(f"{RAW}/{i}-{y}.gz"):
                    os.remove(f"{RAW}/{i}-{y}.gz")
    lost = [i for i in ids if not os.path.exists(f"{HR}/{i}.parquet")]
    if lost:
        print(f"WARNING: {len(lost)} stations could not be prepared:", ", ".join(lost), file=sys.stderr)
