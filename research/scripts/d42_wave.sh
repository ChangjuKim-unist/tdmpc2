#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pids=()
gpu=0
for job in "$@"; do
    read -ra args <<< "$job"
    bash scripts/d42_job.sh "$gpu" "${args[@]}" &
    pids+=("$!")
    gpu=$((gpu+1))
done
ret=0
for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
exit "$ret"
