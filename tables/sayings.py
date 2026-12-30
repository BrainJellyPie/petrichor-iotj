"""Support of the sayings: Tables S-XVIII, S-XIX and S-XX, and the agreement of the signs with the warnings."""

from common import *
from adages import BOOK, KEYS

T = np.load(RES + "/trial.npz", allow_pickle=True)
truth, sure = T["rain_record_2023"][TEST], T["sure"]


def rules():
    t = {}
    for j, (key, _, wording, cloud) in enumerate(BOOK):
        s = 100 * truth[:, j]
        f = np.isfinite(s)
        t[wording] = {
            "cloud sensor": cloud,
            "Votes": 100 * T["speak"][TEST, j].mean(),
            "Support": np.median(s[f]),
            "Holds for": (s[f] > 0).sum(),
            "Stations": f.sum(),
        }
    save(pd.DataFrame(t).T, "tablesS18_S19_sayings", 1)
    print("pairs", np.isfinite(truth).sum(), "clear", sure.sum(), "misleading", (sure & (truth < 0)).sum())


def agreement():
    t = {}
    names = {
        "rain_record_2022": "Rain record",
        "detector_K3": "Detector, K=3",
        "detector_K1": "Detector, K=1",
        "detector_K0": "Detector, K=0",
        "LightGBM": "LightGBM, K=3",
        "majority": "Sayings, majority",
        "FlyingSquid": "FlyingSquid",
        "Snorkel": "Snorkel",
        "Dawid-Skene": "Dawid-Skene",
    }
    for k, n in names.items():
        a = T[k][TEST]
        f = np.isfinite(a) & np.isfinite(truth)
        c = f & sure
        same = [
            np.corrcoef(a[f[:, j], j], truth[f[:, j], j])[0, 1]
            for j in range(a.shape[1])
            if f[:, j].sum() > 30
        ]
        t[n] = {
            "Correlation": np.corrcoef(a[f], truth[f])[0, 1],
            "Error": 100 * np.abs(a[f] - truth[f]).mean(),
            "Sign": 100 * (np.sign(a[c]) == np.sign(truth[c])).mean(),
            "Stations": np.mean(same),
        }
    save(pd.DataFrame(t).T, "tableS20_agreement")


def signs_and_warnings():
    """Sum of the votes times their support from the hindsight labels of 2022, compared with the warnings of 2023."""
    from scipy.stats import spearmanr

    L, p, s = (
        V["L"],
        np.load(RES + "/sky_full_K3_r0_pred.npz")["full"].astype(float),
        np.nan_to_num(T["detector_K3"]),
    )
    rho, high = [], []
    for j, i in enumerate(TEST):
        a = L[i, YEAR23] @ s[i]
        rho.append(spearmanr(a, p[j]).statistic)
        high.append((a[p[j] > np.quantile(p[j], 0.8)] > np.median(a)).mean())
    print(
        "mean rank correlation",
        np.mean(rho).round(2),
        "strongest fifth of the warnings with a sum above its median",
        np.mean(high).round(2),
    )


if __name__ == "__main__":
    rules()
    agreement()
    signs_and_warnings()
