#!/usr/bin/env bash
# Select an idle, CUDA-accessible GPU for this process. Preserve the log from
# each attempt if another job takes the device between the probe and startup.
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_GDN_DECODE_KERNEL=triton
export VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
py="${TREE_PYTHON:-python}"
if [[ -z ${TREE_PYTHON:-} && -x "$HOME/.pixi/envs/default/bin/python" ]]; then
    py="$HOME/.pixi/envs/default/bin/python"
fi
gpu_args=()
if [[ -n ${TREE_GPU:-} ]]; then
    if [[ ! $TREE_GPU =~ ^[0-9]+$ ]]; then
        echo "TREE_GPU must be a physical GPU index" >&2
        exit 2
    fi
    gpu_args=(-i "$TREE_GPU")
    nvidia-smi "${gpu_args[@]}" --query-gpu=index --format=csv,noheader >/dev/null
fi
while true; do
    while IFS=, read -r idx used util; do
        if (( used > 4 || util != 0 )); then continue; fi
        exec 9>"logs/tree-gpu-$idx.lock"
        if ! flock -n 9; then continue; fi
        if [[ -n ${TREE_GPU:-} ]]; then
            if ! compute_pids=$(nvidia-smi -i "$idx" --query-compute-apps=pid --format=csv,noheader,nounits); then
                continue
            fi
            if [[ -n $compute_pids ]]; then continue; fi
        fi
        if ! CUDA_VISIBLE_DEVICES="$idx" "$py" -c 'import torch; torch.empty(1,device="cuda")' >/dev/null 2>&1; then
            continue
        fi
        file="logs/tree-job-$1-$idx-$(date +%s).log"
        echo "$file $*"
        if [[ $1 == kernels ]]; then
            CUDA_VISIBLE_DEVICES="$idx" "$py" -u tree_study/check_kernels.py "${@:2}" >"$file" 2>&1
            exit $?
        fi
        if "$py" -u tree_study/run.py "$@" --gpu "$idx" >"$file" 2>&1; then exit 0; fi
        if ! rg -q 'GPU [0-9]+ is occupied|device\(s\) is/are busy' "$file"; then
            tail -18 "$file"
            exit 1
        fi
    done < <(nvidia-smi "${gpu_args[@]}" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
    sleep 10
done
