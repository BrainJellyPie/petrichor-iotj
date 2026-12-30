"""Division of the stations: the development stations are 48 stations of the United States and a random quarter of the other stations in each band of latitude.
For the stations of the article, the groups in config/station_ids.csv are used.  A warning is given if stations are missing or if the random division differs.
"""

import os, sys, numpy as np, pandas as pd

CACHE = os.environ["ADAGE_CACHE"]
v = np.load(CACHE + "/views.npz", allow_pickle=True)
r = np.random.default_rng(20261230)
band = np.digitize(v["cl"][:, 0], [-23.4, 0, 23.4, 45])
dev = v["pool"] == "us_development"
for b in range(5):
    ix = np.where((v["pool"] == "world") & (band == b))[0]
    dev[r.permutation(ix)[: round(0.25 * len(ix))]] = True
s = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "station_ids.csv"))
ids = [str(i) for i in v["ids"]]
warn = lambda *a: print("WARNING:", *a, file=sys.stderr)
if set(ids) <= set(s.id):
    fixed = s.set_index("id").loc[ids, "group"].eq("development").values
    if ids == list(s.id):
        print("stations, order, and groups of the article")
    else:
        warn(f"{len(s) - len(ids)} stations of the article are missing or the order has changed.")
        warn(
            "The remaining stations keep their groups, but the random selections of the gauge stations differ."
        )
    if (dev != fixed).any():
        other = [i for i, a, b in zip(ids, dev, fixed) if a != b]
        warn("the random division differs from the fixed groups, which are used, for", ", ".join(other))
    dev = fixed
else:
    warn("There are stations that do not belong to the article.  The new random division is used.")
np.save(CACHE + "/dev.npy", dev)
print(int(dev.sum()), "development stations,", int((~dev).sum()), "test stations")
