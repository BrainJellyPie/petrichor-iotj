"""Shared parts of the table scripts: stations, results of all selections, bootstrap samples of countries, and output.

Work folder: ADAGE_CACHE.  Output: ADAGE_OUT (default: results/ beside src/)."""

import glob, os, re, sys, warnings, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import blr, logit, score, sig

WORK = os.environ["ADAGE_CACHE"]
RES = WORK + "/res"
OUT = os.environ.get("ADAGE_OUT", os.path.join(ROOT, "results"))
os.makedirs(OUT + "/tables", exist_ok=True)

V = np.load(WORK + "/views.npz", allow_pickle=True)
DEV = np.load(WORK + "/dev.npy")
DEVELOPMENT, TEST = np.where(DEV)[0], np.where(~DEV)[0]
Y, CLIMATE, IDS = V["y"], V["cl"], V["ids"].astype(str)
YEAR22, YEAR23 = slice(240, 2916), slice(
    2920, 5835
)  # steps of 3 h: training labels of 2022 and scored warnings of 2023
START = np.datetime64("2022-01-01T00", "h").astype(int)

cold = CLIMATE[:, 3] - CLIMATE[:, 4] / 2
ZONE = np.select([cold >= 17, CLIMATE[:, 6] < 58, cold < 0, CLIMATE[:, 0] < 0], [0, 1, 4, 3], 2)
ZONES = ["Tropical", "Dry", "Mild north", "Mild south", "Snow"]

_c = V["ctry"][~DEV]
COUNTRY = [np.where(_c == c)[0] for c in np.unique(_c)]
_r = np.random.default_rng(0)
SAMPLES = [
    np.concatenate([COUNTRY[c] for c in _r.integers(0, len(COUNTRY), len(COUNTRY))]) for _ in range(4000)
]

# results that are no alternatives to PETRICHOR ("full")
OWN = {
    "full",
    "shared",
    "first day",
    "no climate prior",
    "local rain record",
    "detector",
    "_detect in true air",
}
RULES = [
    "Cloud cover",
    "Relative humidity",
    "Zambretti",
    "Sayings, majority",
    "Dawid-Skene",
    "Snorkel",
    "FlyingSquid",
]
SHOWN = {"full": "PETRICHOR", "local rain record": "Local rain record, one year"}


def interval(d):
    """95% bootstrap interval of the mean over the test stations for samples of whole countries."""
    return np.percentile([np.nanmean(d[i]) for i in SAMPLES], [2.5, 97.5])


def load(tag, end=""):
    """Results of all selections of the gauge stations: {selection: file content}."""
    files = sorted(glob.glob(f"{RES}/{tag}_r[0-9]{end}.pkl"))
    return {int(re.search(r"_r(\d)", os.path.basename(f)).group(1)): pd.read_pickle(f) for f in files}


def compared(runs):
    """The selections for which the comparison methods were trained, or all selections if there are none."""
    return {r: d for r, d in runs.items() if "LightGBM" in d["R"]} or runs


def mean(runs, method, score=0, part="R"):
    """Score (%) of each test station, averaged over the selections; None if the method was not evaluated."""
    x = [d[part][method][:, score] for d in runs.values() if method in d.get(part, {})]
    return 100 * np.nanmean(x, 0) if x else None


def alternatives(runs):
    return sorted({m for d in runs.values() for m in d["R"]} - OWN)


def save(table, name, digits=2):
    table = table.round(digits) if isinstance(table, pd.DataFrame) else table
    table.to_csv(f"{OUT}/tables/{name}.csv")
    print(f"\n{name}\n{table.to_string()}", flush=True)


def auroc(y, z, keep=None, least=1):
    """AUROC (%) of each station; NaN if a class has fewer than `least` windows."""
    o = np.full(len(y), np.nan)
    for j in range(len(y)):
        f = np.isfinite(y[j]) & np.isfinite(z[j])
        f = f if keep is None else f & keep[j]
        a = y[j][f]
        if min((a == 1).sum(), (a == 0).sum()) >= least:
            o[j] = 100 * roc_auc_score(a, z[j][f])
    return o
