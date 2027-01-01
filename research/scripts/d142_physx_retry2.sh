#!/usr/bin/env bash
# Design 142 execution aid (infrastructure only; seeds, job lines and outputs unchanged). At two jobs per GPU (D54_PER_GPU=2) Isaac PhysX
# GPU kernel errors ("fail to launch", "Cuda context manager error") appeared in 2 of about 266 log slots in the first 80 min of design 142
# (design 141 at one job per GPU: 0 of 1332 slots; design 46 saw the same errors at two per GPU). The log job rejects such a slot (exit 1)
# but keeps its observations, so the second attempt of d54_slot_t.sh fails the same way; evaluation jobs do not look for the error at all
# (d140_check.py evals now does).
# This loop, every 60 s: an output with the error that no job writes any more (a log slot folder logs/NAME/sNN of an unfinished log, or an
# evaluation folder eval/CAP/UNIT/NAME_COND_sOFF) is renamed to *.physxTS (never deleted; the readers name s03/s06 and the evaluation
# folders exactly, so renamed folders are never read). If no scheduler process (d54_slot_t.sh) for that job is alive, the same job line
# (logs_phase1/2.txt, evals_*.txt) is submitted again through d54_slot_t.sh with the condition's environment, so it reruns with the same
# seed. Every action goes to RUN/physx_retry.txt. Stops when RUN/finished.txt exists or no driver of the design is alive for 30 min.
# Version 2 (2026-12-30 06:50): the errors come from GPU memory pressure (RTX 2080 Ti, 11264 MiB in all; two jobs peak at 9.1-9.9 GB, PhysX
# narrowphase buffers grow with contacts, so fall-heavy runs fail; several evaluations hung or failed again on both attempts at two per
# GPU). Resubmissions therefore run alone (one per GPU, default d54_slot_t.sh rule: empty GPU only); the busy checks look only at jobs
# of the same condition (process working directory) and, for evaluations, the same unit.
# Usage (gpu1 host): d142_physx_retry.sh DESIGN_DIR OFF   e.g. d142_physx_retry.sh /mnt/newssd/cjkim/td/d142 142000
set -uo pipefail
D=$1; OFF=$2
td=/mnt/newssd/cjkim/td
PAT='fail to launch|Cuda context manager error'
rec() { echo "$(date -Iseconds) $*" >> "$D/run/physx_retry.txt"; }
incond() {  # pids on stdin; true if one runs in condition dir $1
    local p r=1; while read -r p; do [[ $(readlink "/proc/$p/cwd" 2> /dev/null) == "$1" ]] && r=0; done; return $r; }  # reads all input
mounted() { local c; for c in $(docker ps -q --filter ancestor=simdist:latest); do
    docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c" 2> /dev/null | grep -qF "$1 " && return 0; done; return 1; }
resubmit() {  # condition dir, job line, extra environment words
    local c=$1 line=$2; shift 2
    local name nui
    name=$(basename "$c"); name=${name#c_}
    read -r _ _ _ _ nui <<< "$(cd "$c" && python3 scripts/d140_lib.py cond "$name")"
    [[ $nui == - ]] && nui=
    (cd "$c" && env -u D54_PER_GPU D54_LOCKDIR=$td/d107/run D134_NUI_N="$nui" D140_NUI="$nui" SPEEDS="0.9 1.2" "$@" \
        nohup bash scripts/d54_slot_t.sh $line >> physx_resubmit.log 2>&1 < /dev/null &)
    rec "resubmitted in $name: $line"
}
idle=0
while [[ ! -e $D/run/finished.txt ]]; do
    if pgrep -f "d14[0-9]_(run|cond|cond_e)\.sh" > /dev/null; then idle=0; else idle=$((idle + 1)); ((idle > 30)) && break; fi
    for c in "$D"/c_*; do
        for s in "$c"/logs/*/s0[0-9]; do
            [[ -d $s ]] || continue
            f=$(dirname "$s"); n=$(basename "$f")
            [[ -s $f/finished.txt ]] && continue
            grep -qE "$PAT" "$s/run.log" 2> /dev/null || continue
            pgrep -f "d107_log_job.sh [0-9] $n " | incond "$c" && continue
            mounted "$s" && continue
            t=$(date +%s); mv "$s" "$s.physx$t" || continue
            rec "renamed ${s#$D/} -> $(basename "$s").physx$t (PhysX GPU error)"
            if pgrep -f "d54_slot_t.sh scripts/d107_log_job.sh $n " | incond "$c"; then rec "  scheduler for $n still alive (its next attempt recollects)"; continue; fi
            line=$(grep -h "d107_log_job.sh $n " "$c"/logs_phase1.txt "$c"/logs_phase2.txt 2> /dev/null | head -1)
            if [[ -z $line ]]; then rec "  no job line for $n"; continue; fi
            resubmit "$c" "$line" D129_RESTAND=1  # alone (version 2)
        done
        for e in "$c"/eval/*/*/*_s"$OFF"; do
            [[ -d $e ]] || continue
            grep -qsE "$PAT" "$e"/run*.log || continue  # 2027-01-01: was cat | grep -q, which under pipefail missed matches (SIGPIPE)
            mounted "$e" && continue
            b=$(basename "$e"); u=$(basename "$(dirname "$e")"); cap=$(basename "$(dirname "$(dirname "$e")")")
            pgrep -f "d84e_ev_job.sh [0-9] ${b%_*_s$OFF} [0n] $cap $u $OFF" | incond "$c" && continue
            pgrep -f "d140_ev_job.sh [0-9] [st] ${b%_*_s$OFF} .* $cap .* $u $OFF" | incond "$c" && continue
            line=$(cat "$c"/evals_*.txt 2> /dev/null | awk -v b="$b" -v u="$u" -v cap="$cap" '$1 ~ /d140_ev_job.sh$/ && $3 "_" $5 "_s" $9 == b && $8 == u && $6 == cap' | head -1)
            t=$(date +%s); mv "$e" "$e.physx$t" || continue
            rec "renamed ${e#$D/} -> $b.physx$t (PhysX GPU error)"
            if [[ -z $line ]]; then rec "  no job line for $b"; continue; fi
            if pgrep -f "d54_slot_t.sh $line" | incond "$c"; then rec "  scheduler for $b still alive (its next attempt reruns it)"; continue; fi
            resubmit "$c" "$line"
        done
    done
    sleep 60
done
rec "physx retry loop ends"
