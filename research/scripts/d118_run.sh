#!/usr/bin/env bash
# Design 118 driver (gpu1 /mnt/newssd/cjkim/td/d118/run): design 112 rule 5 -> rule 3. The per-leg design-107 teachers (p1) are
# trained on (PPO D53_ITERS more iterations) with half of the resets started from student leg-paralysis walking states, then tested
# where design 112 failed (L4): fresh student leg logs, the design-112 leg decision (model L, rule D, T 75 a 0.85 m 1.02), and switch
# logs that hand over at the decision to the design-107 teacher (arm "old") and to the continued teacher (arm "new"), same seeds.
# Stage A: banks (d118_bank.py) from the student leg logs of designs 108, 109, 110 and 112 (read-only); 4 teachers (d118_teacher.sh,
# PPO seed 1, mixture seed base 1180); training checks.
# Stage B: 96 fresh student logs leg{FR,FL,RR,RL}0 x n/0 x 12 (61001-61712, 10 s per speed, 0.9/1.2 m/s, start variation);
# distinctness check; scores (d112_extract.py with the design-112 calibration and leg-calibration walks, read-only); decisions and
# switch points (d112_trigger.py test); switch logs old (swold, iteration 5998) and new (swnew, iteration 5997 + D53_ITERS);
# d112_switch_report.py per arm; d118_compare.py; preservation: both teachers from a normal reset on the same seeds (t{LEG}0_{c},
# 62001-62706, 6 per leg and condition, tlogs_old / tlogs_new); d118_quality.py (P and recorded motion quality).
# Slot locks shared (D54_LOCKDIR). Usage: D53_ITERS=500 d118_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
CAL=$td/d101/run/calib; D7=$td/d107/run; D8=$td/d108/run; D9=$td/d109/run; D10=$td/d110/run; D12=$td/d112/run
: "${D53_ITERS:?}"
export D53_ITERS D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D105_SEED_BASE=1180 D118_SHARE=0.5
export D118_FROM_ROOT=$D7 D118_BANK_DIR=$root/banks D118_FROM_P=p1
export SPEEDS="0.9 1.2"
SET="75 0.85 1.02"
FINAL=$((5997 + D53_ITERS))
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
S="71 72 73 74 75 76"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d118_* scripts/d112_* scripts/d107_tlog_job.sh scripts/d106_tlog_job.sh scripts/d106_teacher_log.py scripts/d105_* scripts/d45_expert.py scripts/d67_expert.py scripts/d67_ndr.py scripts/d62_hold.py scripts/d37_expert.py scripts/leg_fault.py scripts/d107_log_job.sh scripts/d107_vary_log.py scripts/d107_seed_audit.py scripts/d108_seedcheck.py scripts/d100_collect_log.py scripts/d37_eval.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs swold swnew tlogs_old tlogs_new
echo "$(date -Iseconds) d118 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
# ---- stage A: banks and teachers ----
if [[ ! -s banks.txt ]]; then
    docker run --rm -v "$root:/run" -v "$D8/logs:/l8:ro" -v "$D9/logs:/l9:ro" -v "$D10/logs:/l10:ro" -v "$D12/logs:/l12:ro" -w /run simdist:latest \
        python scripts/d118_bank.py /run/banks "/l8:leg*0_*" "/l9:leg*0_*" "/l10:leg*0_*" "/l12:leg*0_*" > banks.tmp 2>&1 && mv banks.tmp banks.txt || { echo "bank failed"; exit 1; }
fi
echo "$(date -Iseconds) banks: $(grep -c '^bank' banks.txt) legs"
l=()
for leg in FR FL RR RL; do l+=("scripts/d118_teacher.sh 1 $leg d118_l_${leg}_p1"); done
printf '%s\n' "${l[@]}" > teachers_jobs.txt
slot "${l[@]}"
: > teachers_check.txt
for leg in FR FL RR RL; do
    d=d118_l_${leg}_p1_028_038/dr
    [[ -s $d/rl_run.txt && -s $d/rl/$(cat $d/rl_run.txt)/policies/policy_$FINAL.pt ]] || { echo "missing teacher $leg"; exit 1; }
    t=$(ls $d/train.*.log | tail -1)
    grep -q "D118 PPO start" "$t" && grep -q "D118 bank reset attached" "$t" && grep -q "D105 legs \['$leg'\]" "$t" || { echo "teacher check failed $leg"; exit 1; }
    { echo "$leg: $(grep 'D118 bank resets' "$t" | tail -1) | $(grep 'D118 check' "$t" | head -3 | tr '\n' ' ')"; } >> teachers_check.txt
done
echo "$(date -Iseconds) finished teachers (iteration $FINAL)"
# ---- stage B: fresh student logs, decisions, switch logs ----
l=()
for x in "legFR0 61000 FR:0" "legFL0 61200 FL:0" "legRR0 61400 RR:0" "legRL0 61600 RL:0"; do read -r g b leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
printf '%s\n' "${l[@]}" > logs_b.txt
slot "${l[@]}"
[[ $(ls -d logs/leg*_61???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 61001)" logs/legFR0_n_61001/s03/run.log || { echo "start variation check failed"; exit 1; }
docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D12/logs:/lcal:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /lcal scores_test.npz "/run/logs:leg*_61???" > extract_test.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_trigger.py test "$SET" scores_test.npz switch.txt 2000 > test.tmp 2>&1 && mv test.tmp test.txt || exit 1
echo "$(date -Iseconds) finished decisions: $(grep -c '' switch.txt) right decisions of ${#l[@]}"
for arm in old new; do
    l=()
    while read -r name leg s03 s06; do
        seed=${name##*_}; c=$(echo "$name" | cut -d_ -f2)
        if [[ $arm == old ]]; then tdr=$D7/d107_l_${leg}_p1_028_038/dr; else tdr=$root/d118_l_${leg}_p1_028_038/dr; fi
        l+=("scripts/d112_switch_job.sh sw_$name 1.0 $seed $c 10 $WALKER $tdr $leg:0 $s03 $s06")
    done < switch.txt
    printf '%s\n' "${l[@]}" > sw$arm.txt
    if [[ $arm == old ]]; then it=5998; else it=$FINAL; fi
    LOGROOT=sw$arm D106_ITER=$it slot "${l[@]}"
    [[ $(ls sw$arm/*/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing switch logs $arm"; exit 1; }
    if [[ $arm == old ]]; then base=$D7; else base=$root; fi
    for f in sw$arm/*/truth.txt; do grep -q "teacher:$base/d1[01][78]_l_[FR][RL]_p1_028_038/dr/[0-9_-]*/$it vary" "$f" || { echo "teacher check failed $arm $f"; exit 1; }; done
    echo "$(date -Iseconds) finished switch logs $arm (${#l[@]})"
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_switch_report.py logs sw$arm switch.txt > l4_$arm.tmp 2>&1 && mv l4_$arm.tmp l4_$arm.txt || exit 1
done
# preservation: both teachers from a normal reset, same seeds (6 per leg and condition)
for arm in old new; do
    l=()
    for x in "FR 62000" "FL 62200" "RR 62400" "RL 62600"; do read -r leg b <<< "$x"
        if [[ $arm == old ]]; then tdr=$D7/d107_l_${leg}_p1_028_038/dr; else tdr=$root/d118_l_${leg}_p1_028_038/dr; fi
        for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
            for j in $(seq 1 6); do l+=("scripts/d107_tlog_job.sh t${leg}0_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $tdr $leg:0"); done
        done
    done
    printf '%s\n' "${l[@]}" > tlogs_$arm.txt
    if [[ $arm == old ]]; then it=5998; base=$D7; else it=$FINAL; base=$root; fi
    LOGROOT=tlogs_$arm D106_ITER=$it slot "${l[@]}"
    [[ $(ls tlogs_$arm/*/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing reset logs $arm"; exit 1; }
    for f in tlogs_$arm/*/truth.txt; do grep -q "teacher:$base/d1[01][78]_l_[FR][RL]_p1_028_038/dr/[0-9_-]*/$it vary" "$f" || { echo "teacher check failed $arm $f"; exit 1; }; done
    echo "$(date -Iseconds) finished reset logs $arm (${#l[@]})"
done
docker run --rm -v "$root:/run" -w /run simdist:latest sh -c "python scripts/d118_quality.py reset tlogs_old tlogs_new > preserve.txt && \
    python scripts/d118_quality.py switch swold switch.txt > quality_old.txt && python scripts/d118_quality.py switch swnew switch.txt > quality_new.txt" || exit 1
python3 scripts/d118_compare.py l4_old.txt l4_new.txt > compare.txt || exit 1
if grep -q '^CHECK FAIL' compare.txt; then v="CHECK FAIL"; elif grep -q '^L4n 만족' compare.txt && grep -q '^P 만족' preserve.txt; then v=PASS; else v=FAIL; fi
{ cat teachers_check.txt; echo; cat test.txt; echo; cat compare.txt; echo; echo "리셋부터 걷기 (보존)"; cat preserve.txt; echo
  echo "바꾼 뒤 동작 품질: 설계 107 선생"; cat quality_old.txt; echo; echo "바꾼 뒤 동작 품질: 이어 학습한 선생"; cat quality_new.txt; echo "VERDICT $v"; } > report.txt
echo "$(date -Iseconds) finished report: $(grep '^L4n\|^개선\|^CHECK' compare.txt | tr '\n' ' ') $(grep '^P ' preserve.txt) VERDICT $v"
date -Iseconds > finished.txt
