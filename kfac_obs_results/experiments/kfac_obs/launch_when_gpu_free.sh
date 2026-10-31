#!/usr/bin/env bash
# Wait until some GPU has >= MIN_FREE_MIB free, then run the given experiment script on it.
# Usage: nohup setsid bash experiments/kfac_obs/launch_when_gpu_free.sh <script.sh> [args...] > waiter.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
MIN_FREE_MIB=${MIN_FREE_MIB:-40000}
while true; do
    gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
          | awk -F', ' -v m="$MIN_FREE_MIB" '$2 >= m {print $1; exit}')
    if [[ -n "$gpu" ]]; then
        echo "$(date '+%F %T') GPU $gpu has >= ${MIN_FREE_MIB} MiB free; launching $*"
        CUDA_VISIBLE_DEVICES=$gpu exec bash "$@"
    fi
    sleep 60
done
