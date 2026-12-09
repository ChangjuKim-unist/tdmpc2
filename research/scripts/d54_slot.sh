#!/usr/bin/env bash
# Design 54: run one job on the first free slot of 0-3 (GPU = slot), waiting until one is free, so that several job pools can
# share the four GPUs with one Isaac job per GPU. Usage: d54_slot.sh SCRIPT ARGS...  (SCRIPT gets GPU first)
set -uo pipefail
script=$1; shift
root=$(cd "$(dirname "$0")/.." && pwd)
while true; do
    for s in 0 1 2 3; do
        exec {fd}>"$root/slot$s.lock"
        if flock -n "$fd"; then
            bash "$script" "$s" "$@"
            status=$?
            if ((status)); then echo "$(date -Iseconds) FAILED (status $status): $script $*" >> "$root/failures.txt"; fi
            exit "$status"
        fi
        exec {fd}>&-
    done
    sleep 20
done
