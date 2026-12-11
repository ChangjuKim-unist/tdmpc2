#!/usr/bin/env bash
# Design 64: one calibration log with a known uniform gain loss (unadapted MPPI), collected and scored exactly like a test log.
# Usage: d64_calib.sh GPU NAME SPEC SEED   e.g. d64_calib.sh 0 calib_ALL035_642 ALL:0.35 642  (ALL:1 = nominal robot)
set -euo pipefail
gpu=$1; name=$2; spec=$3; seed=$4
export D53_LEG="$spec"
exec bash "$(dirname "$0")/d64_ident.sh" "$gpu" "$name" "$seed"
