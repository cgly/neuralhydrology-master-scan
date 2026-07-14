#!/usr/bin/env bash
# AI4Science workshop track: E1 atom ladder (6 groups x 3 seeds) train + test-eval.
# Usage:
#   ./run_all.sh                 # run everything sequentially
#   ./run_all.sh treescan        # only the 12 stacked runs
#   ./run_all.sh cudalstm        # only the 6 per-basin baseline runs
#   ONLY="config_treescan_real_s0.yml" ./run_all.sh   # explicit subset
set -uo pipefail
cd "$(dirname "$0")"

PY="${PY:-/Users/rafael/miniconda3/envs/topo/bin/python}"
FILTER="${1:-}"

configs=$(cat config_list.txt)
[ -n "${ONLY:-}" ] && configs="$ONLY"
[ -n "$FILTER" ] && configs=$(echo "$configs" | grep "$FILTER")

for cfg in $configs; do
    name="${cfg#config_}"; name="${name%.yml}"
    echo "[run_all] === training $name ==="
    "$PY" -m neuralhydrology.nh_run train --config-file "$cfg" || { echo "[run_all] FAILED $name"; continue; }
    run_dir=$(ls -dt runs/ai4s_${name}_* | head -1)
    echo "[run_all] === evaluating $run_dir ==="
    "$PY" -m neuralhydrology.nh_run evaluate --run-dir "$run_dir" --period test
    echo "[run_all] done $name"
done
echo "[run_all] all requested runs finished"
