#!/usr/bin/env bash
# Design 104 driver (gpu1 /mnt/newssd/cjkim/td/d104/run): handover at the first walking fall. New logs: the design-102 walker
# (fixed-range student ensemble d95_k028, 0.9/1.2 m/s, 10 s per speed) with FL K_p 0 and RR K_p 0, 12 per condition (seeds FL
# 26401-26412 n, 26501-26512 0; RR 26601-26612 n, 26701-26712 0), and the planner (design-97 walk, 0.3/0.6 m/s, 5 s per speed) with
# the same faults, 12 per condition (FL 26001-26012 n, 26101-26112 0; RR 26201-26212 n, 26301-26312 0). Student logs scored with
# model F (design-101 calibration), planner logs with model main (design-74/75 calibration, as design 97). d104_handover.py gives
# H1-H3 (with the design-102 stage-B and design-103 identification files and the design-102 fault-free student logs).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
CAL=$td/d101/run/calib
export SPEEDS="0.9 1.2"
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
cpst() { for u in 71 72 73 74 75 76; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d104_* scripts/d102_dev.py scripts/d90_lib.py scripts/d90_extract.py scripts/d100_log_job.sh scripts/d100_collect_log.py scripts/d94_log_job.sh scripts/d54_slot_t.sh > sources.sha256
sha256sum $td/d102/run/scores_free.npz > free102.sha256
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d104 starting"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
l=()
for x in "FL 26000" "RR 26200"; do read -r leg b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do
            l+=("scripts/d100_log_job.sh s${leg}0_${c}_$((bb + 400 + j)) 1.0 $((bb + 400 + j)) $c 10 $WALKER $leg:0")
            l+=("scripts/d104_planner_log_job.sh p${leg}0_${c}_$((bb + j)) 1.0 $((bb + j)) $c 5 $leg:0")
        done
    done
done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/[sp][FR][LR]0_*_26???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores_student.npz "/run/logs:sFL0_*,sRR0_*" > extract_student.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores_planner.npz "/run/logs:pFL0_*,pRR0_*" > extract_planner.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
docker run --rm -v "$root:/run" -v $td/d102/run:/d102run:ro -v $td/d103/run:/d103run:ro -w /run simdist:latest \
    python scripts/d104_handover.py scores_student.npz scores_planner.npz /d102run/scores_free.npz /d102run /d103run 2000 > report.tmp 2>&1 \
    && mv report.tmp report.txt || exit 1
echo "$(date -Iseconds) finished report: $(grep '^VERDICT' report.txt)"
date -Iseconds > finished.txt
