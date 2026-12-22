#!/usr/bin/env bash
# Design 109 driver (gpu1 /mnt/newssd/cjkim/td/d109/run): early handover on residual evidence (rule E, d109_handover.py).
# Stage A (offline, existing logs): the trigger setting is chosen on the design-108 logs (seed-varied; student fault-free/leg logs,
# cap session logs, planner leg logs; read-only). SELECTED NONE -> stop.
# Stage B (fresh logs, seeds 34001-35912, start variation for the student via d107_log_job.sh): student fault-free 24 per condition
# (34001- n, 34101- 0), FL K_p 0 12 (34201-, 34301-), RR K_p 0 12 (34401-, 34501-), cap identification logs 12 per cap and condition
# (0.30 35201-/35301-, 0.33 35401-/35501-, 0.36 35601-/35701-, 0.43 35801-/35901-); planner (design-97 walk, 0.3/0.6 m/s, 5 s, as
# design 104) FL 34601-/34701-, RR 34801-/34901-, fault-free 35001-/35101- (12 each). Distinctness check, scoring (student: model F;
# planner: model main), E1-E4 (d109_handover.py test). Slot locks shared with designs 107/108 (D54_LOCKDIR). Usage: d109_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
CAL=$td/d101/run/calib; DEV=$td/d108/run
export SPEEDS="0.9 1.2"
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d109_* scripts/d104_handover.py scripts/d102_dev.py scripts/d90_lib.py scripts/d90_extract.py scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d108_seedcheck.py scripts/d104_planner_log_job.sh scripts/d100_log_job.sh scripts/d100_collect_log.py scripts/d54_slot_t.sh > sources.sha256
sha256sum $DEV/scores_free.npz $DEV/scores.npz $DEV/scores_planner.npz > dev108.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in 71 72 73 74 75 76; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d109 starting (slot locks in $D54_LOCKDIR)"
# ---- stage A ----
if [[ ! -s dev.txt ]]; then
    docker run --rm -v "$root:/run" -v "$DEV:/dev108:ro" -w /run simdist:latest \
        python scripts/d109_handover.py dev /dev108/scores_free.npz /dev108/scores.npz /dev108/scores_planner.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
fi
sel=$(grep '^SELECTED ' dev.txt)
echo "$(date -Iseconds) stage A: $sel"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; date -Iseconds > finished.txt; exit 0; fi
SET=${sel#SELECTED }
echo "setting $SET walker $WALKER speeds $SPEEDS model F planner main dev $DEV" > params.txt
# ---- stage B ----
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
l=()
for x in "none 34000 24 ALL:1.0" "legFL0 34200 12 FL:0" "legRR0 34400 12 RR:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
for x in "0.30 35200" "0.33 35400" "0.36 35600" "0.43 35800"; do read -r cap b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((bb + j)) $cap $((bb + j)) $c 10 $WALKER"); done
    done
done
for x in "pFL0 34600 FL:0" "pRR0 34800 RR:0" "pnone 35000 ALL:1.0"; do read -r g b leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d104_planner_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 5 $leg"); done
    done
done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/*_3????/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 34201)" logs/legFL0_n_34201/s03/run.log || { echo "start variation check failed"; exit 1; }
docker run --rm -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores_free.npz "/run/logs:none_*_3????,legFL0_*_3????,legRR0_*_3????" > extract_free.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores_cap.npz "/run/logs:pcap*_3????" > extract_cap.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores_planner.npz "/run/logs:pFL0_*,pRR0_*,pnone_*" > extract_planner.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
docker run --rm -v "$root:/run" -w /run simdist:latest \
    python scripts/d109_handover.py test "$SET" scores_free.npz scores_cap.npz scores_planner.npz 2000 > report.tmp 2>&1 && mv report.tmp report.txt || exit 1
echo "$(date -Iseconds) finished report: $(grep '^E1' report.txt) $(grep '^VERDICT' report.txt)"
date -Iseconds > finished.txt
