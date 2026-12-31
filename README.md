# PETRICHOR: rain warnings for weather stations without a rain gauge

This folder contains the code of the experiments, tables, and figures. PETRICHOR estimates the past rain of a station from the readings during and after the rain and uses the result as labels (hindsight labels) for a forecaster that sees only the past. The code compares it with 14 learning methods and seven rules at 190 test stations. Data, results, and trained models are not included. All inputs are public. The station list has to be saved first (see Input data), and the scripts download the rest.

## Contents

| Folder or file | Content |
|---|---|
| `config/station_ids.csv` | Identifiers of the 284 stations in the order of the experiments, their origin (`pool`), their group (development or test), and check values |
| `config/us_station_ids.csv` | Identifiers and groups of the 97 candidate stations of the United States, needed only to repeat the choice of the stations |
| `src/` | Download, features, methods, and experiments |
| `tables/` | One script for each group of tables |
| `fig/` | Collection of the figure data (`make_data.py`) and one script for each figure |
| `env.sh` | Environment variables with the work folder, the output folder, and the number of threads |
| `run.sh` | All commands in the order in which they have to be run |

## Environment

The code is written for Python 3.13 on Linux and does not need a GPU. It needs about 16 GB of memory, 10 GB of disk space for the work folder, and 7 GB for the packages.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The figures use the typeface Inter (https://rsms.me/inter). The styles Regular, Italic, SemiBold, and Bold have to be installed as font files of the system.

`env.sh` sets the following variables, which can be changed before it is loaded. `run.sh` loads it.

| Variable | Default | Meaning |
|---|---|---|
| `ADAGE_CACHE` | `work/` | Work folder with downloads, features, and results of the experiments |
| `ADAGE_OUT` | `results/` | Output folder for tables and figures |
| `OMP_NUM_THREADS` | 2 | Threads of LightGBM and PyTorch |

## Input data

### Station files

Names, countries, positions, and elevations of the stations are not included. They are taken from the public station list of the National Oceanic and Atmospheric Administration (NOAA). Create the folder `work/`, save https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv in it as `isd-history.csv`, and run

```bash
bash run.sh stations
```

This writes the two files that the other scripts read. Their identifiers, order, and groups come from `config/station_ids.csv` and `config/us_station_ids.csv` and do not depend on the list.

| File | Columns |
|---|---|
| `config/stations.csv` | `id`, `USAF`, `WBAN`, `name`, `CTRY`, `LAT`, `LON`, `elev`, `pool`, `group` (284 stations) |
| `config/us_stations.csv` | `USAF`, `WBAN`, `name`, `group` (97 stations) |

- If a station or one of its values is missing in the list, the script names the station and stops without writing a file.
- If a country, position, elevation, or name differs from the list of December 2026 used in the experiments, the script names the stations in a warning and writes the current values. A changed position or elevation can change the climate indices and the results. The columns `check_position` and `check_name` contain the first ten characters of SHA-256 values for this comparison.
- The names do not enter any calculation. In the experiments, the stations of the United States had short names such as the name of the city. The script writes the names of the list instead.

### Observations and forecasts

The scripts download the following data from the National Centers for Environmental Information (NCEI) without registration.

| Data | Script | Stored in |
|---|---|---|
| Integrated Surface Database, 2022 and 2023 | `src/isd.py` | `work/hourly/` (the raw files are deleted after the conversion) |
| Global Forecast System, 1 degree, January to November 2023 | `src/gfs.py` | `work/gfs/`, `work/res/` |
| Climate Forecast System Version 2, operational analysis, 2022 | `src/rainmodel.py` | `work/cfs/` |
| CMORPH climate data record, hourly, 0.25 degrees, 2022 | `src/rainsat.py` | `work/cmorph/` |
| U.S. Climate Reference Network, hourly, 2022 and 2023 | `src/crn_download.py` | `work/crn/` |

The pretrained model `amazon/chronos-bolt-tiny` is downloaded from Hugging Face by `src/chronos_air.py`, and the coastlines of the maps are downloaded from the package `world-atlas` by `fig/make_data.py`.

No further choice of the stations is needed. To repeat the choice, also save `isd-inventory.csv` from https://www.ncei.noaa.gov/pub/data/noaa/ in the work folder and run the following commands after the stage `stations` and before the stage `features`. The list can differ if the inventory has changed since December 2026.

```bash
source env.sh
python src/stations.py
python src/isd.py "$ADAGE_CACHE/candidates.csv"
```

## Commands

Run the stages in this order from the root folder. `bash run.sh all` runs all of them and also needs `work/isd-history.csv`.

| Order | Command | Purpose |
|---|---|---|
| 1 | `bash run.sh stations` | Station files from `work/isd-history.csv` |
| 2 | `bash run.sh data` | Download the hourly reports |
| 3 | `bash run.sh features` | Features, labels, division of the stations, check that the inputs do not use the future |
| 4 | `bash run.sh main` | PETRICHOR and all comparison methods |
| 5 | `bash run.sh parts` | Contribution of the parts, further selections of the gauge stations, climate indices as inputs |
| 6 | `bash run.sh studies` | Traces and signs, transfer, sayings, length of the record, exchanged years, gauge totals, horizons, calibration, and settings |
| 7 | `bash run.sh products` | Labels from a reanalysis and a satellite product |
| 8 | `bash run.sh gfs` | Forecasts of the global model |
| 9 | `bash run.sh network` | U.S. Climate Reference Network |
| 10 | `bash run.sh faults` | Simulated sensor faults and irrigation |
| 11 | `bash run.sh tables` | All tables |
| 12 | `bash run.sh figures` | All figures |

A single experiment can also be run directly, for example the main comparison with three gauge stations and the first random selection:

```bash
source env.sh
python src/main.py 3 0 sky full baselines
```

The first lines of each script explain its arguments. Random selections are numbered from 0 in the code and from 1 in the article. The random numbers are fixed, but the results of the neural networks can change slightly with the version of PyTorch and with the number of threads.

## Stations, selections, and averages

- `config/station_ids.csv` assigns each station to the development or the test stations. `src/split.py` repeats the random division, compares it with this file, and gives a warning if they differ or if stations are missing. The groups in the file are used.
- The K gauge stations of selection r (r = 0, 1, ...) are `numpy.random.default_rng(100 * K + r).permutation(development)[:K]`, and the three groups of the test stations are `numpy.random.default_rng(1000 + r).permutation(190) % 3`, both in the order of `config/station_ids.csv`. `tables/stations.py` writes these lists.
- The training labels belong to the steps of 3 h from January 31 to December 31, 2022, 3 h UTC. The labels at 6 and 9 h UTC on December 31 are left out for all methods because their detector would need readings from 0 h UTC on January 1, 2023, when the first warning is given, or later. `archive` in `src/core.py` applies this rule for each length of the window. The warnings are scored at intervals of 3 h from January 1, 2023, 0 h UTC.
- The usual values of the readings, the climate indices, the scaling of the inputs of the local model, and the factor and shift of the logit are computed from 2022 only. The exceptions are `src/other_year.py`, where 2023 is the archive, and the regressions for the global model in `tables/forecast.py`, which use the rain records of the development stations from 2023.
- The climate distance uses 16 indices. Without a cloud sensor (`basic`, `nosky`), the mean cloud cover is left out, and 15 indices remain.
- The main comparison uses two selections for K = 1 and 10, three for K = 3 (two without a cloud sensor), and one for K = 0 and 94. The scores of each station are averaged over the selections and then over the 190 test stations. The confidence intervals use 4000 bootstrap samples of countries.

## Settings

The settings are written in the scripts and do not have to be passed as arguments. The following ones differ between the parts of the code.

| Setting | Value | Script |
|---|---|---|
| Trees per model | 250, and 200 for the two forecasters from which the climate prior is estimated | `src/petri.py` |
| Training steps of the neural networks | 40, 65, 112, and 300 for K = 1, 3, 10, and 94, but at least 100 for DANN | `src/baselines.py` |
| Training steps of the forecast of the air | 400 | `src/baselines.py` |
| Random selections of days for the length of the record | 4, and 1 for 320 days | `src/exchange.py` |
| Trees that predict the label errors | 120, once with the 58 instrument features and once with all inputs of the warning | `src/plain.py` |
| Mean effect of the simulated irrigation | From 10 to 13 h local time, for each fourth test station (48) and for all 190 test stations | `src/faults_training.py` |

## Results

| Folder | Content |
|---|---|
| `work/res/` | Scores of each station for each experiment, warnings of the first selections, and trained models |
| `results/tables/` | CSV files that are named after the tables of the article, e.g., `table1_auroc.csv` and `tableS9_parts.csv` |
| `results/figures/` | `fig_data.npz` and the figures as PDF files |

The table scripts also print most of the numbers that are given only in the text. `src/cost.py`, `src/thresholds.py`, `src/steps.py`, and the stage `effect` of `src/faults_training.py` print the size of the models, the effect of the settings, and the cooling by the simulated irrigation. `src/causal_check.py` checks that the inputs of a warning do not depend on later readings and that the training does not depend on readings from the time of the first warning or later.

## Names in the code

| Code | Article |
|---|---|
| `sky`, `basic` | All instruments, without a cloud sensor |
| `K`, selection or `rep` | Number of gauge stations, random selection of these stations |
| `full` | PETRICHOR |
| `shared`, `first day` | Shared forecaster, shared forecaster with the climate prior before the local update |
| `local rain record` | Reference whose local update uses the rain record of the station |
| `hindsight` | Labels of the past-rain detector |
| `L`, `G` | Votes of the sayings with sharp and with smooth thresholds |
| `V`, `B` | Votes of the ten physical indicators, features of the detector |
| `X` | Instrument features of the forecaster |
| `y`, `gz` | Label from present-weather reports, gauge total of the same 12 h |

## Sources

The wording of the sayings is taken from H. H. C. Dunwoody, *Weather Proverbs*, Signal Service Notes No. IX, Washington, 1883. The coastlines are the 1:110m land polygons of Natural Earth from the package `world-atlas`. The comparison methods were written for this study from the descriptions in the publications that the article cites, and no code of third parties is included.
