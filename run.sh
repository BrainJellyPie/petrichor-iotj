#!/usr/bin/env bash
# Runs one stage of the experiments: bash run.sh <stage>.  The stages are listed in the order in which they have to be run.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
run() { echo "+ $*"; python -u "$@"; }

stations() { # station files from isd-history.csv in the work folder
  run src/prepare_stations.py
}
data() { # hourly reports of the 284 stations for 2022 and 2023
  run src/isd.py
}
features() { # inputs, labels, division of the stations, and check that the inputs do not use the future
  run src/build.py
  run src/split.py
  run src/causal_check.py
}
main() { # comparison of all methods: number of gauge stations, selection, instruments
  for a in "3 0" "3 1" "3 2" "1 0" "1 1" "10 0" "10 1" "94 0"; do run src/main.py $a sky full baselines; done
  for a in "3 0" "3 1" "1 0" "1 1" "10 0" "10 1" "94 0"; do run src/main.py $a basic full baselines; done
  for a in "0 0" "2 0" "2 1" "3 3" "3 4" "5 0" "5 1" "30 0" "30 1"; do run src/main.py $a sky; done
  run src/rules_nocloud.py
  run src/chronos_air.py test
  run src/chronos_eval.py
  run src/verify.py
}
parts() { # contribution of the parts, further selections, climate indices as inputs
  for v in nonet simple nosay; do for r in 0 1; do run src/main.py 3 $r sky $v; done; done
  for v in nomemory hard noagree blind; do run src/main.py 3 0 sky $v; done
  for r in 0 1; do run src/main.py 1 $r sky noagree; done
  for r in 0 1 2; do run src/plain.py 3 $r; done
  run src/selections.py 1 2 8
  run src/selections.py 3 3 8
  for a in "3 0" "3 1" "3 2" "10 0" "10 1" "94 0"; do run src/climate_lgb.py $a sky; done
}
studies() { # traces and signs, transfer, sayings, length of the record, other years, records, horizons, calibration, settings
  run src/onset.py
  run src/signs.py
  run src/portable.py
  run src/portable.py nosky
  run src/trial.py
  run src/exchange.py
  run src/other_year.py 3 0
  run src/totals.py 3 0
  run src/dense.py 0
  run src/full_record.py 3 0
  for h in 6 24; do run src/hz.py $h; for r in 0 1; do run src/hz_forecast.py $h $r; done; done
  for r in 0 1 2; do run src/calib.py 3 $r; done
  run src/thresholds.py
  run src/steps.py 3 0
  run src/checks.py twolabels 3 0
  for a in "1 0" "1 1" "3 0" "3 1"; do run src/checks.py nocloudindex $a; done
  run src/cost.py
}
products() { # past rain from a reanalysis and a satellite product as labels
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do run src/rainmodel.py 2022$m; done
  run src/rainsat.py
  for r in 0 1 2; do run src/label_source.py 3 $r; done
  run src/label_source.py 0 0
  run src/label_source.py 3 0 basic
}
gfs() { # forecasts of the Global Forecast System that are 0 to 7 days old
  run src/gfs.py 0 1 2 3 5 7
}
network() { # U.S. Climate Reference Network
  run src/crn_download.py
  run src/crn.py build
  for a in "0 0" "1 0" "1 1" "3 0" "3 1" "3 2" "10 0" "10 1" "94 0"; do run src/crn.py $a; done
}
faults() { # simulated sensor faults, sticking humidity sensors, and irrigation
  run src/faults_single.py sky
  run src/faults_single.py basic
  for s in copies train eval evalb; do run src/faults_training.py basic $s; done
  for s in eval evalb effect; do run src/faults_training.py sky $s; done
}
tables() {
  for t in stations accuracy conditions sayings labels forecast network faults; do run tables/$t.py; done
}
figures() {
  run fig/make_data.py
  for f in fig1_method fig2_trace fig3_signs fig4_compare fig5_world fig6_labels fig7_sensors fig8_service figS1_sayings figS2_reasons; do run fig/$f.py; done
}

stages="stations data features main parts studies products gfs network faults tables figures"
case " $stages all " in
  *" ${1:-none} "*) ;;
  *) echo "usage: bash run.sh <stage>, with one of: $stages all"; exit 1 ;;
esac
if [ "$1" = all ]; then for s in $stages; do $s; done; else $1; fi
