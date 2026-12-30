#!/usr/bin/env bash
# Design 143: one identification-walker log (d107_log_job.sh: two 10-s walking slots s03/s06 at SPEEDS, re-stand harness when
# D129_RESTAND=1) under a dev nuisance given on the command line (D134_NUI_N for condition n; "-" with condition 0 = no nuisance).
# Usage: d143_log.sh GPU NUI NAME ALPHA SEED COND SECONDS MEMBERS LEG
set -euo pipefail
gpu=$1; nui=$2; shift 2
case "$4" in
    n) [[ $nui != - ]] || { echo "condition n needs a nuisance" >&2; exit 2; }; export D134_NUI_N=$nui;;
    0) [[ $nui == - ]] || { echo "condition 0 takes no nuisance" >&2; exit 2; };;
    *) exit 2;;
esac
exec bash "$(dirname "$0")/d107_log_job.sh" "$gpu" "$@"
