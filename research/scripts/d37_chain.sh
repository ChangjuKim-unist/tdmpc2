#!/usr/bin/env bash
set -euo pipefail
gpu=$1
label=$2
after_seed=${3:-}
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ -n "$after_seed" ]]; then
    while [[ ! -s "$root/id$after_seed/estimate.json" ]]; do
        kill -0 "$(cat "$root/ident$after_seed.pid")" 2>/dev/null || { echo "ID worker $after_seed stopped"; exit 1; }
        sleep 20
    done
fi
# Only a single job from this pilot uses each device at a time.
while [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; do sleep 10; done
stages=(train export record process distill expert_eval planner_eval)
if [[ $label == baseline ]]; then stages=(expert_eval planner_eval); fi
mkdir -p "$root/$label"
for stage in "${stages[@]}"; do
    if [[ -s "$root/$label/$stage.ok" ]]; then continue; fi
    echo "START $label $stage $(date -Iseconds)"
    bash "$root/scripts/d37_stage.sh" "$gpu" "$label" "$stage" > "$root/$label/$stage.$(date +%s).log" 2>&1
    echo "DONE $label $stage $(date -Iseconds)"
done
