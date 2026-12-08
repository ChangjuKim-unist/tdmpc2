#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for i in 1 5 9 13 17; do
    bash scripts/d42_wave.sh "calibrate nominal $i" "calibrate nominal $((i+1))" "calibrate nominal $((i+2))" "calibrate nominal $((i+3))"
    date -Iseconds
done
date -Iseconds > calibration-complete.txt
