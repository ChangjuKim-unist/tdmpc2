#!/usr/bin/env bash
# Design 92: run jobs one after another on one fixed GPU slot, waiting in line for its lock (d54_slot.sh polls, so a busy pool that
# refills its slots at once would starve a second pool). Usage: d92_slot.sh SLOT JOBFILE   (one "SCRIPT ARGS..." per line; GPU = slot)
set -uo pipefail
s=$1; jobs=$2
root=$(cd "$(dirname "$0")/.." && pwd)
while read -r -a j; do
    (
        flock 7
        bash "${j[0]}" "$s" "${j[@]:1}" < /dev/null
        status=$?
        if ((status)); then echo "$(date -Iseconds) FAILED (status $status): ${j[*]}" >> "$root/failures.txt"; fi
    ) 7>"$root/slot$s.lock"
done < "$jobs"
