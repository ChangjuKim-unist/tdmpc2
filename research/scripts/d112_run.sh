#!/usr/bin/env bash
# Design 112 driver (gpu1 /mnt/newssd/cjkim/td/d112/run): the student decides the paralysed leg itself with model L (model F refitted
# with student leg-paralysis calibration walks, d112_extract.py; rule D, d112_trigger.py), then the leg's design-107 teacher walks
# (switch logs, d112_switch_log.py). Walker R = d95_k028 ensemble at 0.9/1.2 m/s with design 37's start variation everywhere.
# Stage A: 16 leg calibration logs lcal{LEG}_{c}_42001-42016 (70 s per slot, 2 per leg and condition), 48 development student logs
# legFR0/legRL0 (42101-42148, 12 per leg and condition), 48 development teacher logs tFR0/tRL0 (42201-42248, 3 per teacher, leg and
# condition); distinctness check; teacher pick (d112_teacher_pick.py with the design-107 gate logs for FL and RR); development
# scores of the design-108/109/110 student logs (read-only) and the new ones; rule-D selection. SELECTED NONE -> stop.
# Stage B (fresh): fault-free 24 per condition (43001-/43101-), legs FR, FL, RR, RL K_p 0 12 per condition (43201-43912), caps 0.30,
# 0.33, 0.36, 0.43 12 per condition (44001-44712); distinctness check; scores; L1-L3 and the switch list; switch logs for every
# right decision; L4 and the switch-log check. Slot locks shared (D54_LOCKDIR). Usage: d112_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
CAL=$td/d101/run/calib; D7=$td/d107/run; D8=$td/d108/run; D9=$td/d109/run; D10=$td/d110/run
export SPEEDS="0.9 1.2"
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d112_* scripts/d110_handover.py scripts/d109_handover.py scripts/d104_handover.py scripts/d102_dev.py scripts/d90_lib.py scripts/d90_extract.py scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_tlog_job.sh scripts/d106_teacher_log.py scripts/d107_seed_audit.py scripts/d108_seedcheck.py scripts/d100_log_job.sh scripts/d100_collect_log.py scripts/d37_eval.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in 71 72 73 74 75 76; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
tdr() { echo "$D7/d107_l_$1_$2_028_038/dr"; }
mkdir -p checkpoints/students logs swlogs
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
echo "$(date -Iseconds) d112 starting (slot locks in $D54_LOCKDIR)"
# ---- stage A ----
if [[ ! -s dev.txt ]]; then
    l=(); sd=42000
    for c in n 0; do for leg in FR FL RR RL; do for j in 1 2; do sd=$((sd + 1))
        l+=("scripts/d107_log_job.sh lcal${leg}_${c}_$sd 1.0 $sd $c 70 $WALKER $leg:0"); done; done; done
    sd=42100
    for leg in FR RL; do for c in n 0; do for j in $(seq 1 12); do sd=$((sd + 1))
        l+=("scripts/d107_log_job.sh leg${leg}0_${c}_$sd 1.0 $sd $c 10 $WALKER $leg:0"); done; done; done
    sd=42200
    for leg in FR RL; do for c in n 0; do for j in $(seq 1 12); do sd=$((sd + 1))
        l+=("scripts/d107_tlog_job.sh t${leg}0_${c}_$sd 1.0 $sd $c 10 $(tdr $leg p$((1 + sd % 4))) $leg:0"); done; done; done
    printf '%s\n' "${l[@]}" > logs_a.txt
    slot "${l[@]}"
    [[ $(ls logs/*_42???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing stage A logs"; exit 1; }
    echo "$(date -Iseconds) finished stage A logs (${#l[@]})"
    grep -q "D107 start variation installed (seed 42101)" logs/legFR0_n_42101/s03/run.log || { echo "start variation check failed"; exit 1; }
    docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit_a.txt 2>&1 || { echo "seed audit failed"; exit 1; }
    python3 scripts/d108_seedcheck.py < seed_audit_a.txt > seedcheck_a.txt || { echo "seed check failed: $(tail -1 seedcheck_a.txt)"; exit 1; }
    echo "$(date -Iseconds) stage A $(tail -1 seedcheck_a.txt)"
    docker run --rm -v "$root:/run" -v "$D7/tlogs:/d7tl:ro" -w /run simdist:latest python scripts/d112_teacher_pick.py /d7tl /run/logs > teachers.tmp 2>&1 && mv teachers.tmp teachers.txt || exit 1
    sha256sum $D8/logs/*/s0?/observations.npz $D9/logs/*/s0?/observations.npz $D10/logs/*/s0?/observations.npz 2>/dev/null | sha256sum > dev_logs.sha256
    docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D8:/d8:ro" -v "$D9:/d9:ro" -v "$D10:/d10:ro" -w /run simdist:latest sh -c \
        "python scripts/d112_extract.py /calib /run/logs scores_dev108.npz '/d8/logs:none_*,legFL0_*,legRR0_*,pcap*' && \
         python scripts/d112_extract.py /calib /run/logs scores_dev109.npz '/d9/logs:none_*,legFL0_*,legRR0_*,pcap*' && \
         python scripts/d112_extract.py /calib /run/logs scores_dev110.npz '/d10/logs:none_*,legFL0_*,legRR0_*,pcap*' && \
         python scripts/d112_extract.py /calib /run/logs scores_dev112.npz '/run/logs:legFR0_*_421??,legRL0_*_421??'" > extract_dev.log 2>&1 || exit 1
    echo "$(date -Iseconds) finished development scores"
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_trigger.py dev \
        scores_dev108.npz,scores_dev109.npz,scores_dev110.npz,scores_dev112.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
fi
sel=$(grep '^SELECTED ' dev.txt)
echo "$(date -Iseconds) stage A: $sel | $(grep '^TEACHER' teachers.txt | tr '\n' ' ')"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; echo "VERDICT STOP (stage A)" >> report.txt; date -Iseconds > finished.txt; exit 0; fi
SET=${sel#SELECTED }
declare -A TP; while read -r _ leg p; do TP[$leg]=$p; done < <(grep '^TEACHER' teachers.txt)
echo "setting $SET teachers FR ${TP[FR]} FL ${TP[FL]} RR ${TP[RR]} RL ${TP[RL]} walker $WALKER speeds $SPEEDS model L (calibration $CAL + logs/lcal*)" > params.txt
# ---- stage B ----
l=()
for x in "none 43000 24 ALL:1.0" "legFR0 43200 12 FR:0" "legFL0 43400 12 FL:0" "legRR0 43600 12 RR:0" "legRL0 43800 12 RL:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
for x in "0.30 44000" "0.33 44200" "0.36 44400" "0.43 44600"; do read -r cap b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((bb + j)) $cap $((bb + j)) $c 10 $WALKER"); done
    done
done
printf '%s\n' "${l[@]}" > logs_b.txt
slot "${l[@]}"
[[ $(ls -d logs/*_4[34]???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 43201)" logs/legFR0_n_43201/s03/run.log || { echo "start variation check failed"; exit 1; }
docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /run/logs scores_test.npz "/run/logs:none_*_43???,leg*_43???,pcap*_44???" > extract_test.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
docker run --rm -v "$root:/run" -w /run simdist:latest \
    python scripts/d112_trigger.py test "$SET" scores_test.npz switch.txt 2000 > test.tmp 2>&1 && mv test.tmp test.txt || exit 1
echo "$(date -Iseconds) finished test: $(grep '^L1' test.txt)"
l=()
while read -r name leg s03 s06; do
    seed=${name##*_}; c=$(echo "$name" | cut -d_ -f2)
    l+=("scripts/d112_switch_job.sh sw_$name 1.0 $seed $c 10 $WALKER $(tdr $leg ${TP[$leg]}) $leg:0 $s03 $s06")
done < switch.txt
printf '%s\n' "${l[@]}" > swlogs.txt
slot "${l[@]}"
[[ $(ls swlogs/*/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing switch logs"; exit 1; }
echo "$(date -Iseconds) finished switch logs (${#l[@]})"
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_switch_report.py logs swlogs switch.txt > l4.tmp 2>&1 && mv l4.tmp l4.txt || exit 1
{ cat test.txt; echo; echo "바꾼 뒤 걷기 (선생 FR ${TP[FR]} FL ${TP[FL]} RR ${TP[RR]} RL ${TP[RL]})"; cat l4.txt; } > report.txt
if grep -q '^CHECK FAIL' l4.txt; then v="CHECK FAIL"
elif grep -q '^L1 만족 · L2 만족 · L3 만족' test.txt && grep -q '^L4 만족' l4.txt; then v=PASS; else v=FAIL; fi
echo "VERDICT $v" >> report.txt
echo "$(date -Iseconds) finished report: $(grep '^L1' test.txt) · $(grep '^L4\|^CHECK' l4.txt | tr '\n' ' ') VERDICT $v"
date -Iseconds > finished.txt
