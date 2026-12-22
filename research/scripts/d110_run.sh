#!/usr/bin/env bash
# Design 110 driver (gpu1 /mnt/newssd/cjkim/td/d110/run): early handover with a leg-versus-rest evidence trigger and a fall-precursor
# alarm (rule E2, d110_handover.py; precursor d110_precursor.py).
# Stage A (offline, existing logs of designs 108 and 109, read-only): fit the precursor on their student logs, score them, choose the
# setting on the pooled logs. SELECTED NONE -> stop.
# Stage B (fresh logs, seeds 36001-37912, layout as design 109 stage B): student fault-free 24 per condition (36001-/36101-), FL K_p 0
# 12 (36201-/36301-), RR K_p 0 12 (36401-/36501-), cap 12 per cap and condition (0.30 37201-/37301-, 0.33 37401-/37501-,
# 0.36 37601-/37701-, 0.43 37801-/37901-); planner FL 36601-/36701-, RR 36801-/36901-, fault-free 37001-/37101- (12 each).
# Distinctness check, scoring, precursor scores (model from stage A), E1-E4. Slot locks shared (D54_LOCKDIR). Usage: d110_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
CAL=$td/d101/run/calib; D8=$td/d108/run; D9=$td/d109/run
export SPEEDS="0.9 1.2"
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d110_* scripts/d109_handover.py scripts/d104_handover.py scripts/d102_dev.py scripts/d90_lib.py scripts/d90_extract.py scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d108_seedcheck.py scripts/d104_planner_log_job.sh scripts/d100_log_job.sh scripts/d100_collect_log.py scripts/d54_slot_t.sh > sources.sha256
sha256sum $D8/scores_free.npz $D8/scores.npz $D8/scores_planner.npz $D9/scores_free.npz $D9/scores_cap.npz $D9/scores_planner.npz > dev.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in 71 72 73 74 75 76; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d110 starting (slot locks in $D54_LOCKDIR)"
# ---- stage A ----
if [[ ! -s dev.txt ]]; then
    docker run --rm -v "$root:/run" -v "$D8:/d8:ro" -v "$D9:/d9:ro" -w /run simdist:latest sh -c \
        "python scripts/d110_precursor.py fit precursor.json /d8 /d9 && python scripts/d110_precursor.py score precursor.json /d8 prec_d108.npz && python scripts/d110_precursor.py score precursor.json /d9 prec_d109.npz" > precursor.log 2>&1 || exit 1
    docker run --rm -v "$root:/run" -v "$D8:/d8:ro" -v "$D9:/d9:ro" -w /run simdist:latest \
        python scripts/d110_handover.py dev /d8/scores_free.npz,/d9/scores_free.npz /d8/scores.npz,/d9/scores_cap.npz \
        /d8/scores_planner.npz,/d9/scores_planner.npz prec_d108.npz,prec_d109.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
fi
sel=$(grep '^SELECTED ' dev.txt)
echo "$(date -Iseconds) stage A: $(head -1 precursor.log | cut -c1-120) | $sel"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; date -Iseconds > finished.txt; exit 0; fi
SET=${sel#SELECTED }
echo "setting $SET lead 10 walker $WALKER speeds $SPEEDS model F planner main dev $D8 $D9" > params.txt
# ---- stage B ----
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
l=()
for x in "none 36000 24 ALL:1.0" "legFL0 36200 12 FL:0" "legRR0 36400 12 RR:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
for x in "0.30 37200" "0.33 37400" "0.36 37600" "0.43 37800"; do read -r cap b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((bb + j)) $cap $((bb + j)) $c 10 $WALKER"); done
    done
done
for x in "pFL0 36600 FL:0" "pRR0 36800 RR:0" "pnone 37000 ALL:1.0"; do read -r g b leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d104_planner_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 5 $leg"); done
    done
done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/*_3????/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 36201)" logs/legFL0_n_36201/s03/run.log || { echo "start variation check failed"; exit 1; }
docker run --rm -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores_free.npz "/run/logs:none_*_3????,legFL0_*_3????,legRR0_*_3????" > extract_free.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores_cap.npz "/run/logs:pcap*_3????" > extract_cap.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores_planner.npz "/run/logs:pFL0_*,pRR0_*,pnone_*" > extract_planner.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d110_precursor.py score precursor.json /run prec_test.npz >> precursor.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
docker run --rm -v "$root:/run" -w /run simdist:latest \
    python scripts/d110_handover.py test "$SET" scores_free.npz scores_cap.npz scores_planner.npz prec_test.npz 2000 > report.tmp 2>&1 && mv report.tmp report.txt || exit 1
echo "$(date -Iseconds) finished report: $(grep '^E1' report.txt) $(grep '^VERDICT' report.txt)"
date -Iseconds > finished.txt
