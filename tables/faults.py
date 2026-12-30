"""Simulated sensor faults, sticking humidity sensors and irrigation: Table S-XXVI."""

from common import *

COLUMNS = ["LightGBM", "Forecast + detect", "full", "local rain record"]
t = {}


def add(name, file, kind, training=None):
    z = np.load(f"{RES}/{file}.npz", allow_pickle=True)
    s = 100 * np.nanmean(z["R"][..., 0], 0)
    s = s if training is None else s[training]
    for k, fault in enumerate(z["fault"].astype(str)):
        for m in COLUMNS:
            t.setdefault((kind, SHOWN.get(m, m)), {}).setdefault(
                name.get(fault, fault), s[k, list(z["meth"].astype(str)).index(m)]
            )


same = {
    "sun-heated shield": "Sun-heated shield",
    "damp sensor drift": "Humidity drift",
    "rough readings": "Rounded and noisy",
    "vane turned": "Wind vane turned",
    "hours lost": "Hours lost",
    "coarse cloud": "Coarse cloud sensor",
    "all together": "All together",
    "sticking humidity sensor": "Humidity sensor sticks",
    "irrigation": "Sprinkler irrigation",
    "none": "None",
}
add(same, "faults_single_sky", "All instruments")
add(same, "faults_training_sky", "All instruments", 0)
add(same, "sticking_sky", "All instruments", 0)
for k, kind in enumerate(("Without a cloud sensor", "Without a cloud sensor, faults in training")):
    add(same, "faults_training_basic", kind, k)
    add(same, "sticking_basic", kind, k)
save(
    pd.DataFrame(t).reindex(
        [
            same[k]
            for k in (
                "none",
                "sun-heated shield",
                "damp sensor drift",
                "rough readings",
                "vane turned",
                "hours lost",
                "coarse cloud",
                "all together",
                "sticking humidity sensor",
                "irrigation",
            )
        ]
    ),
    "tableS26_faults",
)
