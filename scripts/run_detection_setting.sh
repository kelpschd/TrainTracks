#!/usr/bin/env bash
# Run batch_pipeline.py with a detection setting, saving results and the log in standard places.
#
# Usage (from the repo root, with $DS set to the experiment folder):
#     scripts/run_detection_setting.sh 0.00013 10 sg100_Well1_1001 sg1035_Well4_1016
#
#   arg 1   LoG threshold
#   arg 2   density filter N (--blob-filter)
#   rest    movie ids (at least one; running every movie is deliberately not the default, so held-out movies
#           are not processed by accident)
#
# Results go to   $DS/results_t<threshold digits>_n<N>/        (for example results_t00013_n10)
# The log goes to $DS/benchmark_logs/<setting>__<date-time>.log (one new file per run, never overwritten)
# Optional ILP settings (environment variables; they are added to the folder and log names):
#     EDGE_CONST=-36   -> --edge-selected-constant -36   (results folder gets _e36)
#     MAX_EDGE=20      -> --max-edge-distance 20         (results folder gets _d20)
# caffeinate keeps the Mac awake for the length of the run. Extra options can be passed through BATCH_EXTRA, for
# example:  BATCH_EXTRA="--jobs 3" scripts/run_detection_setting.sh 0.00013 10 <movies...>
#           EDGE_CONST=-36 MAX_EDGE=20 scripts/run_detection_setting.sh 0.00013 10 sg1035_Well4_1016
set -euo pipefail

: "${DS:?Set DS to the experiment folder first, e.g. export DS=/path/to/experiment}"
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 THRESHOLD BLOB_FILTER MOVIE [MOVIE ...]" >&2
    exit 2
fi
thr="$1"
n="$2"
shift 2

digits="$(printf '%s' "$thr" | sed -e 's/^0\.//' -e 's/\.//g')"   # 0.00013 -> 00013
tracking_args=()
suffix=""
if [ -n "${EDGE_CONST:-}" ]; then
    tracking_args+=(--edge-selected-constant "$EDGE_CONST")
    suffix="${suffix}_e${EDGE_CONST#-}"
fi
if [ -n "${MAX_EDGE:-}" ]; then
    tracking_args+=(--max-edge-distance "$MAX_EDGE")
    suffix="${suffix}_d${MAX_EDGE}"
fi
tag="t${digits}_n${n}${suffix}"
out="$DS/results_${tag}"
logdir="$DS/benchmark_logs"
mkdir -p "$logdir"
log="$logdir/${tag}__$(date +%Y%m%d-%H%M%S).log"

movie_args=()
for m in "$@"; do
    movie_args+=(--movie "$m")
done

echo "Setting : threshold=$thr, blob_filter=$n${EDGE_CONST:+, edge_selected_constant=$EDGE_CONST}${MAX_EDGE:+, max_edge_distance=$MAX_EDGE}"
echo "Results : $out"
echo "Log     : $log"
# shellcheck disable=SC2086
caffeinate -i python scripts/batch_pipeline.py \
    --threshold "$thr" --blob-filter "$n" --output-dir "$out" --skip-existing \
    "${movie_args[@]}" ${tracking_args[@]+"${tracking_args[@]}"} ${BATCH_EXTRA:-} 2>&1 | tee "$log"
