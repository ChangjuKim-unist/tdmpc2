#!/usr/bin/env bash
# Design 55: one calibration log with a known one-leg fault (unadapted MPPI), collected and scored exactly like a test log.
# Usage: d55_calib.sh GPU NAME LEGSPEC SEED   e.g. d55_calib.sh 0 calib_FL025_552 FL:0.25 552
set -euo pipefail
gpu=$1; name=$2; spec=$3; seed=$4
export D53_LEG="$spec"
exec bash "$(dirname "$0")/d54_ident.sh" "$gpu" "$name" "$seed"
