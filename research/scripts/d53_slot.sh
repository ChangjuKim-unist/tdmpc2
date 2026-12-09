#!/usr/bin/env bash
# Run one job in the first free slot of the pair OFFSET, OFFSET+1; GPU = slot. Usage: d53_slot.sh OFFSET SCRIPT ARGS...
set -uo pipefail
offset=$1; script=$2; shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
for ((s = offset; s < offset + 2; s++)); do
    exec {fd}>"$root/slot$s.lock"
    if flock -n "$fd"; then
        bash "$script" "$s" "$@"
        status=$?
        if ((status)); then echo "$(date -Iseconds) FAILED (status $status): $script $*" >> "$root/failures.txt"; fi
        exit "$status"
    fi
    exec {fd}>&-
done
echo "$(date -Iseconds) no free slot: $script $*" >> "$root/failures.txt"
exit 1
