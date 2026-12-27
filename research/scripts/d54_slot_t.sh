#!/usr/bin/env bash
# Design 99 (gpu1): d54_slot.sh with time limits (design 100 adds d100_log_job.sh, design 104 d104_planner_log_job.sh, design 105 d105_slotjob.sh, design 106 d106_slotjob.sh, d106_teacher.sh and d106_tlog_job.sh, design 107 d107_slotjob.sh, d107_teacher.sh, d107_log_job.sh, d107_tlog_job.sh, design 112 d112_switch_job.sh, design 140 d140_ev_job.sh). Takes the first free slot of 0-3 (GPU = slot, one Isaac job per GPU) whose GPU
# is not used by anyone else (memory <= 600 MiB when we hold the slot), then runs SCRIPT under a time limit (retraining 4 h,
# logs and tests 25 min). On timeout or failure it stops this job's containers (matched by a key in their mount sources; only
# our simdist containers), records the attempt in failures.txt and retries once on a free slot. Usage: d54_slot_t.sh SCRIPT ARGS...
# Design 108: D54_LOCKDIR (default the design root) holds the slot locks, so that two designs running at once share one lock per GPU.
# Design 112: the slots a design may use are D54_SLOTS, else the words of ROOT/slots.txt (read again at every try, so that two
# designs can split the GPUs while running), else 0 1 2 3. Scheduling only; jobs and their outputs are unchanged.
set -uo pipefail
script=$1; shift
root=$(cd "$(dirname "$0")/.." && pwd)
tag() { printf '%03d_%03d' "$(python3 -c "print(round($1 * 100))")" "$(python3 -c "print(round($2 * 100))")"; }
case "$(basename "$script")" in
    d93_slotjob.sh|d105_slotjob.sh) limit=4h; key="/$5_$(tag "$3" "$4")";;   # none SEED LO HI PREFIX SEEDS...
    d106_slotjob.sh) limit=4h; key="/$2_028_038";;              # SEED PREFIX SEEDS...
    d106_teacher.sh) limit=2h; key="/$2_028_038";;              # SEED PREFIX
    d107_slotjob.sh) limit=4h; key="/$2_028_038";;              # SEED PREFIX SEEDS...
    d107_teacher.sh) limit=2h; key="/$3_028_038";;              # SEED LEG PREFIX
    d118_teacher.sh) limit=2h; key="/$3_028_038";;              # SEED LEG PREFIX (design 118)
    d94_log_job.sh|d99_log_job.sh|d104_planner_log_job.sh) limit=25m; key="/logs/$1/";;  # NAME ALPHA SEED COND SECONDS [MEMBERS|LEG]
    d100_log_job.sh|d106_tlog_job.sh|d107_log_job.sh|d107_tlog_job.sh|d112_switch_job.sh) limit=25m; key="/$1/";;  # NAME ... (LOGROOT may differ)
    d84_job.sh) limit=25m; key="/eval/$5/$6/$3_$4_s$7";;       # D84_MEMBERS=.. D66_NUISANCE=.. NAME COND CAP UNIT OFFSET
    d140_ev_job.sh) limit=25m; key="/eval/$5/$7/$2_$4_s$8";;  # KIND NAME SPEC COND CAP LEG UNIT OFF (design 140)
    d121_slow_job.sh) limit=25m; key="/eval/$6/$7/$4_$5_s$8";; # D84_MEMBERS=.. D66_NUISANCE=.. D122_VX_SCALE=.. NAME COND CAP UNIT OFFSET (design-121 rule-2 check)
    *) echo "unknown job $script" >&2; exit 2;;
esac
cleanup() {
    for c in $(docker ps -q --filter ancestor=simdist:latest); do
        m=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c")
        if [[ $m == *"$root"* && $m == *"$key"* ]]; then docker stop "$c" > /dev/null; fi
    done
}
run_on_free_slot() {
    while true; do
        for s in ${D54_SLOTS:-$(cat "$root/slots.txt" 2>/dev/null || echo 0 1 2 3)}; do
            exec {fd}>"${D54_LOCKDIR:-$root}/slot$s.lock"
            if flock -n "$fd"; then
                used=$(nvidia-smi -i "$s" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
                if ((used <= 600)); then
                    timeout --kill-after=60 "$limit" bash "$script" "$s" "$@"
                    local st=$?
                    exec {fd}>&-
                    return $st
                fi
            fi
            exec {fd}>&-
        done
        sleep 30
    done
}
status=1
for attempt in 1 2; do
    run_on_free_slot "$@"
    status=$?
    ((status == 0)) && exit 0
    cleanup
    echo "$(date -Iseconds) attempt $attempt FAILED (status $status, limit $limit): $script $*" >> "$root/failures.txt"
done
exit "$status"
