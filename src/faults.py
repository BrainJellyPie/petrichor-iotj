"""Simulated faults of low-cost sensors: 1 sun-heated shield, 2 drift of the humidity sensor, 3 rounded and noisy readings, 4 wind vane turned by 90 degrees, 5 one hour in three lost, 6 cloud cover in three classes."""

import numpy as np


def spoil(g, k, r, lh):
    g = g.copy()
    T, Td = g["T"].values.copy(), g.Td.values.copy()
    es = lambda t: np.exp(17.625 * t / (243.04 + t))
    RH = 100 * es(Td) / es(T)
    inv = lambda rh, t: (lambda q: 243.04 * q / (17.625 - q))(
        np.log(np.clip(rh, 2, 100) / 100) + 17.625 * t / (243.04 + t)
    )
    n = len(g)
    if k == 1:
        sun = np.clip(np.sin((lh - 6) / 12 * np.pi), 0, 1) * (
            1 - 0.7 * np.nan_to_num(g.cc.values, nan=4.0) / 8
        )
        g["T"] = T + 0.5 + 3.0 * sun
        g["Td"] = np.minimum(Td, g["T"])  # humidity sensor sits in the same warm air
    if k == 2:
        q = np.clip(RH + 4 + 8 * np.arange(n) / n, 2, 100)
        g["Td"] = inv(q, T)
    if k == 3:
        g["T"] = np.round(T + r.normal(0, 0.5, n))
        q = np.round(np.clip(RH + r.normal(0, 4, n), 2, 100) / 5) * 5
        g["Td"] = inv(q, g["T"].values)
        g["P"] = np.round(g.P + r.normal(0, 0.7, n))
        g["ws"] = np.maximum(0, np.round(g.ws + r.normal(0, 0.5, n)))
    if k == 4:
        g["wd"] = (g.wd + 90) % 360
    if k == 5:
        bad = r.random(n) < 1 / 3
        g[bad] = np.nan
        g[["T", "Td", "P", "ws", "wd"]] = g[["T", "Td", "P", "ws", "wd"]].ffill(limit=12)
        g[["cc", "ce"]] = g[["cc", "ce"]].ffill(limit=12)
    if k == 6:
        g["cc"] = np.select([g.cc <= 2, g.cc <= 6], [1.0, 5.0], 8.0)
        g["ce"] = np.where(g.cc == 8, 1200.0, 7600.0)
    return g
