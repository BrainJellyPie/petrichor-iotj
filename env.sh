# Settings of all scripts.  Use from the root folder: source env.sh
export ADAGE_CACHE="${ADAGE_CACHE:-$PWD/work}"        # work folder: input data, features, and results of the experiments
export ADAGE_OUT="${ADAGE_OUT:-$PWD/results}"         # tables and figures
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"        # threads of LightGBM and PyTorch
mkdir -p "$ADAGE_CACHE/res" "$ADAGE_CACHE/fig" "$ADAGE_OUT/tables" "$ADAGE_OUT/figures"
