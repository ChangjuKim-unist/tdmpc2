#!/usr/bin/env bash
# Design 123 driver (gpu1 /mnt/newssd/cjkim/td/d123/run): design 120 rule 3 (teacher-continuation family failed L4n twice) -> slow
# hand-over after the leg decision. Fresh student leg logs leg{FR,FL,RR,RL}0 x n/0 x 12 (94001-94712), design-112 decision (model L,
# rule D, T 75 a 0.85 m 1.02), switch logs at the same decision ticks to the design-120 per-leg teachers (iteration 7496) with the
# slot's command unchanged (swold) and with the slow command (swnew, D123_SLOW=0.5: target position re-anchored at the switch, target
# speed 0.5 m/s for the rest of the slot). d112_switch_report.py per arm, d118_compare.py (labels 120 / 123), quality (d118_quality.py
# switch) and speed given up (d123_speed.py). Verdict: CHECK ok and L4n (slow arm: mean walking falls after the switch <= 0.25 in all
# 8 cells). Slot locks shared (D54_LOCKDIR). Usage: d123_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
CAL=$td/d101/run/calib; D12=$td/d112/run; D20=$td/d120/run
export SPEEDS="0.9 1.2"
SET="75 0.85 1.02"; IT=7496; SLOW=0.5
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
S="71 72 73 74 75 76"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d123_* scripts/d118_compare.py scripts/d118_quality.py scripts/d112_* scripts/d106_teacher_log.py scripts/d107_log_job.sh scripts/d107_vary_log.py scripts/d107_seed_audit.py scripts/d108_seedcheck.py scripts/d100_collect_log.py scripts/d37_eval.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs swold swnew
echo "$(date -Iseconds) d123 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
for leg in FR FL RR RL; do d=$D20/d120_l_${leg}_p1_028_038/dr; [[ -s $d/rl/$(cat $d/rl_run.txt)/policies/policy_$IT.pt ]] || { echo "missing teacher $leg"; exit 1; }; done
echo "teachers $D20/d120_l_{FR,FL,RR,RL}_p1_028_038 iteration $IT; slow arm D123_SLOW=$SLOW; logs 94001-94712; setting $SET" > params.txt
# ---- fresh student logs, decisions ----
l=()
for x in "legFR0 94000 FR:0" "legFL0 94200 FL:0" "legRR0 94400 RR:0" "legRL0 94600 RL:0"; do read -r g b leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
printf '%s\n' "${l[@]}" > logs_b.txt
slot "${l[@]}"
[[ $(ls -d logs/leg*_94???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 94001)" logs/legFR0_n_94001/s03/run.log || { echo "start variation check failed"; exit 1; }
docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D12/logs:/lcal:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /lcal scores_test.npz "/run/logs:leg*_94???" > extract_test.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_trigger.py test "$SET" scores_test.npz switch.txt 2000 > test.tmp 2>&1 && mv test.tmp test.txt || exit 1
echo "$(date -Iseconds) finished decisions: $(grep -c '' switch.txt) right decisions of ${#l[@]}"
# ---- switch logs: design-120 teacher, command unchanged (old) and slow (new) ----
for arm in old new; do
    l=()
    while read -r name leg s03 s06; do
        seed=${name##*_}; c=$(echo "$name" | cut -d_ -f2)
        l+=("scripts/d112_switch_job.sh sw_$name 1.0 $seed $c 10 $WALKER $D20/d120_l_${leg}_p1_028_038/dr $leg:0 $s03 $s06")
    done < switch.txt
    printf '%s\n' "${l[@]}" > sw$arm.txt
    if [[ $arm == old ]]; then LOGROOT=sw$arm D106_ITER=$IT D123_SLOW= slot "${l[@]}"; else LOGROOT=sw$arm D106_ITER=$IT D123_SLOW=$SLOW slot "${l[@]}"; fi
    [[ $(ls sw$arm/*/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing switch logs $arm"; exit 1; }
    for f in sw$arm/*/truth.txt; do
        grep -q "teacher:$D20/d120_l_[FR][RL]_p1_028_038/dr/[0-9_-]*/$IT vary" "$f" || { echo "teacher check failed $arm $f"; exit 1; }
        if [[ $arm == new ]]; then grep -q " slow $SLOW\$" "$f" || { echo "slow check failed $f"; exit 1; }; else ! grep -q " slow " "$f" || { echo "old arm is slow $f"; exit 1; }; fi
    done
    if [[ $arm == new ]]; then
        k=$(grep -l "D123 slow command after the switch: target $SLOW m/s" sw$arm/*/s0[36]/run.log | wc -l)
        echo "$(date -Iseconds) slow-command lines in $k slot logs" >> slowcheck.txt
        ((k >= ${#l[@]})) || { echo "slow-command line missing ($k)"; exit 1; }
    fi
    echo "$(date -Iseconds) finished switch logs $arm (${#l[@]})"
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_switch_report.py logs sw$arm switch.txt > l4_$arm.tmp 2>&1 && mv l4_$arm.tmp l4_$arm.txt || exit 1
done
docker run --rm -e D118_OLD=120 -e "D118_NEW=123" -v "$root:/run" -w /run simdist:latest sh -c "python scripts/d118_quality.py switch swold switch.txt > quality_old.txt && \
    python scripts/d118_quality.py switch swnew switch.txt > quality_new.txt && python scripts/d123_speed.py swold swnew switch.txt > speed.txt" || exit 1
D118_OLD=120 D118_NEW=123 python3 scripts/d118_compare.py l4_old.txt l4_new.txt > compare.txt || exit 1
if grep -q '^CHECK FAIL' compare.txt; then v="CHECK FAIL"; elif grep -q '^L4n 만족' compare.txt; then v=PASS; else v=FAIL; fi
{ cat params.txt; echo; cat test.txt; echo; echo "설계 120 = 명령 그대로, 설계 123 = 느린 명령 ($SLOW m/s), 선생은 둘 다 설계 120"; cat compare.txt; echo
  echo "바꾼 뒤 속도 (적기만 함)"; cat speed.txt; echo
  echo "바꾼 뒤 동작 품질: 명령 그대로"; cat quality_old.txt; echo; echo "바꾼 뒤 동작 품질: 느린 명령"; cat quality_new.txt; echo "VERDICT $v"; } > report.txt
echo "$(date -Iseconds) finished report: $(grep '^L4n\|^개선\|^CHECK' compare.txt | tr '\n' ' ') VERDICT $v"
date -Iseconds > finished.txt
