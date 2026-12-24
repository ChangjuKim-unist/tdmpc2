#!/usr/bin/env bash
# Design 121 rule-2 check (not registered): d54_slot.sh adapter as d84_job.sh with the student's forward-command scale.
# Usage: d121_slow_job.sh GPU D84_MEMBERS=... D66_NUISANCE=... D122_VX_SCALE=... NAME COND CAP UNIT OFFSET
set -euo pipefail
gpu=$1; export "$2" "$3" "$4"; shift 4
[[ ${D122_VX_SCALE:?} ]]
exec bash "$(dirname "$0")/d121_slow_ev_job.sh" "$gpu" "$@"
