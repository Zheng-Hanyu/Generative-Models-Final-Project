#!/usr/bin/env bash
# Each attempt has its own directory; only a 'complete' marker qualifies for comparisons.
set -eu
cd "$(dirname "$0")/.."
gpu=$1
tag=$2
shift 2
case "$gpu" in 0|7) ;; *) exit 2 ;; esac
export TREE_GPU="$gpu" TREE_GPU_MEM="${TREE_GPU_MEM:-0.78}" TREE_SAMPLES="${TREE_SAMPLES:-16}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
py="${TREE_PYTHON:-$HOME/.pixi/envs/default/bin/python}"
mkdir -p logs results-specpilot-port
export TREE_RUN_DIR
TREE_RUN_DIR=$(mktemp -d "$PWD/results-specpilot-port/$tag-XXXXXX")
exec >"$TREE_RUN_DIR/launch.log" 2>&1
printf '%q ' env "TREE_GPU=$gpu" "TREE_GPU_MEM=$TREE_GPU_MEM" "TREE_SAMPLES=$TREE_SAMPLES" "TREE_PYTHON=$py"
while IFS= read -r variable; do
    case "$variable" in
        TREE_RUN_DIR|TREE_GPU|TREE_GPU_MEM|TREE_SAMPLES|TREE_PYTHON) ;;
        TREE_*) printf '%q ' "$variable=${!variable}" ;;
    esac
done < <(compgen -e | sort)
printf '%q ' "$0" "$gpu" "$tag" "$@"
printf '\n'
exec 9>"logs/tree-gpu-$gpu.lock"
flock -n 9 || exit 75
snapshot=$(mktemp -d "$PWD/.tree-run-XXXXXX")
cp tree_study/*.py "$snapshot/"
trap 'mv "$snapshot" "$TREE_RUN_DIR/source"' EXIT
if "$py" -u "$snapshot/exclusive_run.py" "$gpu" "$py" -u "$snapshot/run.py" "$@" --gpu "$gpu"; then
    touch "$TREE_RUN_DIR/complete"
else
    status=$?
    printf '%s\n' "$status" >"$TREE_RUN_DIR/exit-status"
    exit "$status"
fi
