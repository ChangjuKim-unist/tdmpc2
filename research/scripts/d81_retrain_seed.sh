#!/usr/bin/env bash
# Design 81: d67_retrain.sh with the PPO seed of the teacher set by D81_PPO_SEED (d45_expert.py, default 1).
# Usage: d81_retrain_seed.sh GPU PPO_SEED LO HI PREFIX SEED...
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; shift 2
exec bash "$(dirname "$0")/d67_retrain.sh" "$gpu" "$@"
