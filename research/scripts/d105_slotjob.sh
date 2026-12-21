#!/usr/bin/env bash
# Design 105: d54_slot_t.sh adapter for d105_retrain.sh (skips a finished retraining). Same arguments as d93_slotjob.sh (the first,
# TEACHER_FROM, must be none). Usage: d105_slotjob.sh GPU none PPO_SEED LO HI PREFIX SEED...
set -euo pipefail
gpu=$1; [[ $2 == none ]] || { echo "d105_slotjob.sh takes no TEACHER_FROM" >&2; exit 2; }; shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
tag=$(printf "%03d_%03d" "$(python3 -c "print(round($2*100))")" "$(python3 -c "print(round($3*100))")")
if [[ -s "$root/$4_$tag/finished.txt" ]]; then exit 0; fi
exec bash "$(dirname "$0")/d105_retrain.sh" "$gpu" "$@"
