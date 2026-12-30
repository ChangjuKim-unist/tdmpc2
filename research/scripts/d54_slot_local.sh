#!/usr/bin/env bash
# Design 98 (local RTX 3060): replacement of d54_slot.sh for one GPU. Runs SCRIPT with GPU 0 under a time limit (retraining 4 h,
# logs and tests 25 min). On timeout or failure it stops this job's containers (matched by a key in their mount sources), records
# the attempt in failures.txt and retries once. Concurrency is set by the caller (xargs -P). Usage: d54_slot_local.sh SCRIPT ARGS...
# Design 143: jobs d105_slotjob.sh (4 h) and d143_log.sh (25 min); with D54_LOCAL_WAIT_MIB set (default unset = no wait, as before),
# every attempt first waits until the GPU's used memory is at most that many MiB (the display alone uses about 400-500 MiB).
# Design 144: jobs d107_log_job.sh and d100_log_job.sh (identification and calibration logs; 45 min when SECONDS > 10, else 25 min;
# key = LOGROOT/NAME).
set -uo pipefail
script=$1; shift
root=$(cd "$(dirname "$0")/.." && pwd)
tag() { printf '%03d_%03d' "$(python3 -c "print(round($1 * 100))")" "$(python3 -c "print(round($2 * 100))")"; }
case "$(basename "$script")" in
    d93_slotjob.sh) limit=4h; key="/$5_$(tag "$3" "$4")";;   # none SEED LO HI PREFIX SEEDS...
    d105_slotjob.sh) limit=4h; key="/$5_$(tag "$3" "$4")";;  # none SEED LO HI PREFIX SEEDS... (design 143)
    d143_log.sh) limit=25m; key="/$2/";;                       # NUI NAME ALPHA SEED COND SECONDS MEMBERS LEG (design 143)
    d107_log_job.sh|d100_log_job.sh)                            # NAME ALPHA SEED COND SECONDS MEMBERS [LEG] (design 144; LOGROOT)
        limit=$( (($5 > 10)) && echo 45m || echo 25m); key="/${LOGROOT:-logs}/$1/";;
    d94_log_job.sh) limit=25m; key="/logs/$1/";;               # NAME ALPHA SEED COND SECONDS
    d84_job.sh) limit=25m; key="/eval/$5/$6/$3_$4_s$7";;       # D84_MEMBERS=.. D66_NUISANCE=.. NAME COND CAP UNIT OFFSET
    *) echo "unknown job $script" >&2; exit 2;;
esac
cleanup() {
    for c in $(docker ps -q --filter ancestor=simdist:latest); do
        if docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c" | grep -q -- "$key"; then docker stop "$c" > /dev/null; fi
    done
}
status=1
for attempt in 1 2; do
    if [[ -n ${D54_LOCAL_WAIT_MIB:-} ]]; then  # design 143
        while (( $(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ') > D54_LOCAL_WAIT_MIB )); do sleep 10; done
    fi
    timeout --kill-after=60 "$limit" bash "$script" 0 "$@"
    status=$?
    ((status == 0)) && exit 0
    cleanup
    echo "$(date -Iseconds) attempt $attempt FAILED (status $status, limit $limit): $script $*" >> "$root/failures.txt"
done
exit "$status"
