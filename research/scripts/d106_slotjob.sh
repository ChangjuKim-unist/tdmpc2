#!/usr/bin/env bash
# Design 106: d54_slot_t.sh adapter for d106_retrain.sh (skips a finished retraining). Usage: d106_slotjob.sh GPU PPO_SEED PREFIX SEED...
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ -s "$root/$3_028_038/finished.txt" ]]; then exit 0; fi
exec bash "$(dirname "$0")/d106_retrain.sh" "$@"
