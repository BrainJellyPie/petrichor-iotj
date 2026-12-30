"""Candidates from the ISD inventory: the stations of the United States in config/us_stations.csv with enough reports (96 of 97) and 460 other stations by
farthest-point sampling.  Needs isd-history.csv and isd-inventory.csv of NOAA in the work folder and the output of prepare_stations.py.
"""

import json, os, sys, numpy as np, pandas as pd

CACHE = os.environ["ADAGE_CACHE"]
HERE = os.path.dirname(os.path.abspath(__file__))
M = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def candidates(years=(2022, 2023), floor=660):
    inv = pd.read_csv(CACHE + "/isd-inventory.csv", dtype={"USAF": str, "WBAN": str})
    his = pd.read_csv(CACHE + "/isd-history.csv", dtype={"USAF": str, "WBAN": str}).set_index(
        ["USAF", "WBAN"]
    )
    for y in years:
        a = inv[inv.YEAR.astype(int) == y].set_index(["USAF", "WBAN"])[M].astype(int).min(axis=1)
        his = his.join(a.rename(f"m{y}"), how="inner")
        his = his[his[f"m{y}"] >= floor]
    his = his[his.LAT.notna() & (his.LAT.abs() + his.LON.abs() > 0)].reset_index()
    his["elev"] = pd.to_numeric(his["ELEV(M)"], errors="coerce")
    return his[his.elev > -400]


def xyz(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1)


def farthest(df, n, start=0, cap=None):
    """Greedy farthest-point sampling on the sphere with a cap per country."""
    P = xyz(df.LAT.values, df.LON.values)
    d = np.full(len(df), 9.0)
    out = []
    cnt = {}
    i = start
    ok = np.ones(len(df), bool)
    while len(out) < n and ok.any():
        out.append(i)
        c = df.CTRY.iloc[i]
        cnt[c] = cnt.get(c, 0) + 1
        d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
        ok[i] = False
        if cap and cnt[c] >= cap.get(c, cap["*"]):
            ok &= (df.CTRY != c).values
        i = int(np.argmax(np.where(ok, d, -1)))
    return df.iloc[out]


if __name__ == "__main__":
    h = candidates()
    us = pd.read_csv(HERE + "/../config/us_stations.csv", dtype=str)
    us = {(r.USAF, r.WBAN): (r["name"], "us_" + r.group) for _, r in us.iterrows()}
    h["key"] = list(zip(h.USAF, h.WBAN))
    U = h[h.key.isin(us)].copy()
    U["name"] = [us[k][0] for k in U.key]
    U["pool"] = [us[k][1] for k in U.key]
    W = h[(h.CTRY != "US") & h.CTRY.notna() & (h.LAT > -62)].reset_index(drop=True)
    cap = {
        "*": 14,
        "CA": 26,
        "AS": 40,
        "BR": 34,
        "RS": 34,
        "CH": 34,
        "IN": 24,
        "JA": 14,
        "KS": 12,
        "AR": 24,
        "SF": 14,
    }
    S = farthest(W, 460, start=int(np.argmin(np.abs(W.LAT - 37.5) + np.abs(W.LON - 127))), cap=cap).copy()
    S["name"] = [str(a).title().replace("'", "") for a in S["STATION NAME"]]
    S["pool"] = "world"
    A = pd.concat([U, S])[["USAF", "WBAN", "name", "CTRY", "LAT", "LON", "elev", "pool"]]
    A["id"] = A.USAF + "-" + A.WBAN
    A.to_csv(CACHE + "/candidates.csv", index=False)
    print(A.pool.value_counts().to_dict())
    print(S.CTRY.value_counts().to_dict())
