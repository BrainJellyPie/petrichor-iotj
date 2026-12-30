"""The rules without a rain record for stations without a cloud sensor: the combinations of the sayings use only the 29 sayings that do not need clouds."""

from types import SimpleNamespace
import baselines as bl
from petri import *
from adages import SKY

v = np.load(CACHE + "/views.npz", allow_pickle=True)
X = np.load(CACHE + "/X.npy", mmap_mode="r")
target = np.where(~np.load(CACHE + "/dev.npy"))[0]
L = v["L"][:, :, ~SKY]
d = SimpleNamespace(
    X=np.asarray(X[:, :, :26]),
    L=L,
    hist=slice(240, 2916),
    test=slice(2920, 5835),
    S=len(L),
    T=L.shape[1],
    J=L.shape[2],
    cl=v["cl"],
    y=v["y"],
)
R = {k: evaluate(d, target, z) for k, z in bl.rules(d, target)[0].items() if k != "Cloud cover"}
pd.to_pickle(R, CACHE + "/res/rules_nocloud.pkl")
print({k: (100 * np.nanmean(r[:, 0])).round(2) for k, r in R.items()})
