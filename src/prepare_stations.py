"""Station files of the experiments from the public station list of NOAA.
config/station_ids.csv and config/us_station_ids.csv fix the identifiers, their order, and the groups.  Names, countries, positions, and elevations are taken from
isd-history.csv in its current state, and config/stations.csv and config/us_stations.csv are written.  A warning is given if a station is missing in the list or if its entry has changed
since the experiments.  Arguments: isd-history.csv (default: this file in the work folder)"""

import hashlib, os, sys, pandas as pd

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config")
SOURCE = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
FIELDS = ["USAF", "WBAN", "STATION NAME", "CTRY", "LAT", "LON", "ELEV(M)"]
digest = lambda *a: hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:10]
warn = lambda *a: print("WARNING:", *a, file=sys.stderr)


def public_list(path):
    if not os.path.exists(path):
        sys.exit(f"{path} is missing.  Save {SOURCE} under this name first.")
    h = pd.read_csv(path, dtype=str)
    if lack := [c for c in FIELDS if c not in h]:
        sys.exit(f"{path} does not contain the columns {', '.join(lack)}.  No station file was written.")
    return h[FIELDS].assign(id=h.USAF + "-" + h.WBAN).set_index("id")


def entries(ids, h):
    """Entries of the list in the order of the identifiers.  Stops if one is missing, because the order and the groups must not change."""
    twice = sorted(set(h.index[h.index.duplicated()]) & set(ids.id))
    if twice:
        warn(
            f"{len(twice)} of {len(ids)} stations occur more than once in the list, the first entry is used:",
            ", ".join(twice),
        )
    e = h[~h.index.duplicated()].reindex(ids.id)
    number = e[["LAT", "LON", "ELEV(M)"]].apply(pd.to_numeric, errors="coerce")
    lost = e.index[e.USAF.isna() | e.CTRY.isna() | e["STATION NAME"].isna() | number.isna().any(axis=1)]
    if len(lost):
        warn(f"{len(lost)} of {len(ids)} stations are missing or incomplete in the list:", ", ".join(lost))
        sys.exit("No station file was written.  Use an isd-history.csv that contains all stations.")
    e[["LAT", "LON", "ELEV(M)"]] = number
    return e


def compare(ids, column, now, what):
    changed = [i for i, a, b in zip(ids.id, ids[column], now) if a != b]
    if changed:
        warn(
            f"{len(changed)} of {len(ids)} stations differ from the experiments in {what}:",
            ", ".join(changed),
        )
    return len(changed)


def write(table, name):
    table.to_csv(os.path.join(CONFIG, name), index=False)
    print(f"config/{name}: {len(table)} stations")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["ADAGE_CACHE"], "isd-history.csv")
    h = public_list(path)
    ids = pd.read_csv(os.path.join(CONFIG, "station_ids.csv"), dtype=str)
    us = pd.read_csv(os.path.join(CONFIG, "us_station_ids.csv"), dtype=str)
    e, f = entries(ids, h), entries(us, h)
    title = lambda s: s.str.title().str.replace("'", "").values
    name = lambda t: [digest(i, n) for i, n in t["STATION NAME"].items()]
    position = [digest(*r) for r in e[["CTRY", "LAT", "LON", "ELEV(M)"]].itertuples()]
    n = compare(ids, "check_position", position, "country, position, or elevation")
    if n:
        warn("The climate indices, the climate groups, and the results can differ from the article.")
    n += compare(ids, "check_name", name(e), "the name (without effect on the results)")
    n += compare(us, "check_name", name(f), "the name (U.S. list, without effect on the results)")
    write(
        pd.DataFrame(
            dict(
                id=ids.id.values,
                USAF=e.USAF.values,
                WBAN=e.WBAN.values,
                name=title(e["STATION NAME"]),
                CTRY=e.CTRY.values,
                LAT=e.LAT.values,
                LON=e.LON.values,
                elev=e["ELEV(M)"].values,
                pool=ids.pool.values,
                group=ids.group.values,
            )
        ),
        "stations.csv",
    )
    write(
        pd.DataFrame(
            dict(USAF=f.USAF.values, WBAN=f.WBAN.values, name=title(f["STATION NAME"]), group=us.group.values)
        ),
        "us_stations.csv",
    )
    print(
        "The entries of all stations agree with the list used in the experiments."
        if n == 0
        else f"{n} differences, see the warnings."
    )
