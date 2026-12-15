#!/usr/bin/env bash
# Design 84: d54_slot.sh adapter. Usage: d84_job.sh GPU D84_MEMBERS=... D66_NUISANCE=... NAME COND CAP UNIT OFFSET
set -euo pipefail
gpu=$1; export "$2" "$3"; shift 3
exec bash "$(dirname "$0")/d84e_ev_job.sh" "$gpu" "$@"
