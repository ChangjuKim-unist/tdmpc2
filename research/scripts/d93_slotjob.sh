#!/usr/bin/env bash
# Design 93: d54_slot.sh adapter (skips a finished retraining). Usage: d93_slotjob.sh GPU TEACHER_FROM|none PPO_SEED LO HI PREFIX SEED...
set -euo pipefail
gpu=$1; from=$2; shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
tag=$(printf "%03d_%03d" "$(python3 -c "print(round($2*100))")" "$(python3 -c "print(round($3*100))")")
if [[ -s "$root/$4_$tag/finished.txt" ]]; then exit 0; fi
if [[ $from != none ]]; then export TEACHER_FROM=$from; fi
exec bash "$(dirname "$0")/d93_retrain.sh" "$gpu" "$@"
