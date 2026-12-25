#!/usr/bin/env bash
# Design 133 driver (gpu1 /mnt/newssd/cjkim/td/d133/run): design 131 rule 2 (L2 not met) -> recalibrate the leg decision models on
# leg calibration walks collected with the operator re-stand. Stage A: 16 re-stand calibration walks lcal{LEG}_{c}_82801-82816
# (design 112 layout: 2 per leg and condition, 70 s per slot, student walker, leg K_p 0); models L and C refitted with them
# (d112_extract.py, calibration $CAL unchanged otherwise); the design-131 student logs (re-stand, 240) scored with the new models are
# the development data; d112_trigger.py dev over models L and C (D133_DEV_MODELS="L C", design-112 grid, constraints and order,
# ties to L). SELECTED NONE -> stop (stage A). Stage B: fresh re-stand student logs as design 131 (fault-free 81001-81124, legs
# 81201-81912, caps 82001-82712), test with the chosen model and setting (L1-L3), switch logs to the design-120 teacher with a 0.5 s
# stand then 0.3 m/s, L4n. Verdict: checks, L1, L2, L3, L4n. Slot locks shared (D54_LOCKDIR). Usage: d133_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
export D129_RESTAND=1
CAL=$td/d101/run/calib; D31=$td/d131/run; D20=$td/d120/run
export SPEEDS="0.9 1.2"
IT=7496; SLOW=0.3; STAND=0.5
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
S="71 72 73 74 75 76"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d133_* scripts/d131_* scripts/d129_* scripts/d123_* scripts/d118_quality.py scripts/d112_* scripts/d110_handover.py scripts/d106_teacher_log.py scripts/d107_log_job.sh scripts/d107_vary_log.py scripts/d107_seed_audit.py scripts/d108_seedcheck.py scripts/d100_collect_log.py scripts/d37_eval.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs swnew
echo "$(date -Iseconds) d133 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
for leg in FR FL RR RL; do d=$D20/d120_l_${leg}_p1_028_038/dr; [[ -s $d/rl/$(cat $d/rl_run.txt)/policies/policy_$IT.pt ]] || { echo "missing teacher $leg"; exit 1; }; done
echo "decision models L and C refitted with re-stand calibration walks logs/lcal*_828?? (calibration $CAL otherwise), development data $D31/logs (design 131), dev over L C (design-112 grid); re-stand D129_RESTAND=1 in all logs; teachers $D20/d120_l_{FR,FL,RR,RL}_p1_028_038 iteration $IT; hand-over D123_SLOW=$SLOW D123_STAND=$STAND; free 81001-81124 legs 81201-81912 caps 82001-82712" > params.txt
# ---- stage A: re-stand leg calibration walks, refit, development on the design-131 logs ----
l=(); sd=82800
for leg in FR FL RR RL; do for c in n 0; do for j in 1 2; do sd=$((sd + 1))
    l+=("scripts/d107_log_job.sh lcal${leg}_${c}_$sd 1.0 $sd $c 70 $WALKER $leg:0"); done; done; done
printf '%s\n' "${l[@]}" > logs_a.txt
[[ $(ls -d logs/lcal*_828??/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || slot "${l[@]}"
[[ $(ls -d logs/lcal*_828??/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing calibration logs"; exit 1; }
echo "$(date -Iseconds) finished calibration logs (${#l[@]})"
for f in logs/lcal*_828??/truth.txt; do grep -q " restand\$" "$f" || { echo "restand truth check failed $f"; exit 1; }; done
n=$(grep -l "D129 re-stand installed" logs/lcal*_828??/s0[36]/run.log | wc -l)
((n == 2 * ${#l[@]})) || { echo "re-stand line missing in calibration logs ($n of $((2 * ${#l[@]})))"; exit 1; }
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d129_restand_check.py "logs/lcal*_828??" > restand_a.tmp 2>&1 && mv restand_a.tmp restand_a.txt || exit 1
echo "$(date -Iseconds) calibration $(tail -1 restand_a.txt)"
grep -q '^R ok' restand_a.txt || { echo "R failed (calibration)"; exit 1; }
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D31/logs:/d31:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /run/logs scores_dev.npz "/d31:none_*_73???,leg*_73???,pcap*_74???" > extract_dev.log 2>&1 || exit 1
grep -c "calibration logs \['lcal" extract_dev.log | grep -qx 8 || { echo "calibration log lines missing in extract_dev.log"; exit 1; }
grep "calibration logs" extract_dev.log | grep -q "_421" && { echo "old calibration logs used"; exit 1; }
docker run --rm -e "D133_DEV_MODELS=L C" -v "$root:/run" -w /run simdist:latest python scripts/d112_trigger.py dev scores_dev.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
sel=$(grep '^SELECTED ' dev.txt); MODEL=$(grep '^SELECTED_MODEL ' dev.txt | cut -d' ' -f2)
echo "$(date -Iseconds) stage A: model $MODEL $sel"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; echo "VERDICT STOP (stage A)" >> report.txt; date -Iseconds > finished.txt; exit 0; fi
SET=${sel#SELECTED }
export D131_MODEL=$MODEL
echo "selected model $MODEL setting $SET" >> params.txt
# ---- fresh student logs with the re-stand ----
l=()
for x in "none 81000 24 ALL:1.0" "legFR0 81200 12 FR:0" "legFL0 81400 12 FL:0" "legRR0 81600 12 RR:0" "legRL0 81800 12 RL:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
for x in "0.30 82000" "0.33 82200" "0.36 82400" "0.43 82600"; do read -r cap b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((bb + j)) $cap $((bb + j)) $c 10 $WALKER"); done
    done
done
printf '%s\n' "${l[@]}" > logs_b.txt
B="logs/none_*_81??? logs/leg*_81??? logs/pcap*_82???"
fb() { for p in $B; do ls -d $p/finished.txt 2>/dev/null; done | wc -l; }
[[ $(fb) == ${#l[@]} ]] || slot "${l[@]}"  # rerun: no slot calls when all are done
[[ $(fb) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 81201)" logs/legFR0_n_81201/s03/run.log || { echo "start variation check failed"; exit 1; }
for f in $(for p in $B; do echo $p/truth.txt; done); do grep -q " restand\$" "$f" || { echo "restand truth check failed $f"; exit 1; }; done
n=$(grep -l "D129 re-stand installed" $(for p in $B; do echo $p/s0[36]/run.log; done) | wc -l)
((n == 2 * ${#l[@]})) || { echo "re-stand line missing in student logs ($n of $((2 * ${#l[@]})))"; exit 1; }
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d129_restand_check.py "logs/*_8[12]???" > restand.tmp 2>&1 && mv restand.tmp restand.txt || exit 1
echo "$(date -Iseconds) $(tail -1 restand.txt)"
grep -q '^R ok' restand.txt || { echo "R failed"; exit 1; }
docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /run/logs scores_test.npz "/run/logs:none_*_81???,leg*_81???,pcap*_82???" > extract_test.log 2>&1 || exit 1
docker run --rm -e D131_MODEL=$MODEL -v "$root:/run" -w /run simdist:latest python scripts/d112_trigger.py test "$SET" scores_test.npz switch.txt 2000 > test.tmp 2>&1 && mv test.tmp test.txt || exit 1
grep -q "모델 $MODEL, 무작위" test.txt || { echo "model $MODEL check failed"; exit 1; }
echo "$(date -Iseconds) finished decisions: $(grep -c '' switch.txt) right decisions of 96 leg logs; $(grep '^L1' test.txt)"
# ---- switch logs with the re-stand: design-120 teacher, 0.5 s stand then 0.3 m/s ----
l=()
while read -r name leg s03 s06; do
    seed=${name##*_}; c=$(echo "$name" | cut -d_ -f2)
    l+=("scripts/d112_switch_job.sh sw_$name 1.0 $seed $c 10 $WALKER $D20/d120_l_${leg}_p1_028_038/dr $leg:0 $s03 $s06")
done < switch.txt
printf '%s\n' "${l[@]}" > swnew.txt
[[ $(ls swnew/*/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || LOGROOT=swnew D106_ITER=$IT D123_SLOW=$SLOW D123_STAND=$STAND slot "${l[@]}"
[[ $(ls swnew/*/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing switch logs"; exit 1; }
for f in swnew/*/truth.txt; do
    grep -q "teacher:$D20/d120_l_[FR][RL]_p1_028_038/dr/[0-9_-]*/$IT vary" "$f" || { echo "teacher check failed $f"; exit 1; }
    grep -q " slow $SLOW stand $STAND restand\$" "$f" || { echo "slow/restand truth check failed $f"; exit 1; }
done
n=$(grep -l "D129 re-stand installed" swnew/*/s0[36]/run.log | wc -l)
((n == 2 * ${#l[@]})) || { echo "re-stand line missing in switch logs ($n of $((2 * ${#l[@]})))"; exit 1; }
k=$(grep -l "D123 slow command after the switch: target $SLOW m/s" swnew/*/s0[36]/run.log | wc -l)
ks=$(grep -l "D125 stand after the switch: speed scale 0" swnew/*/s0[36]/run.log 2>/dev/null | wc -l)
e=0; for f in $(grep -l "D125 stand after the switch" swnew/*/s0[36]/run.log); do  # a stand that runs past the slot end has no slow line
    grep -q "D123 slow command after the switch" "$f" && continue
    to=$(grep -o "to tick [0-9]*" "$f" | head -1 | cut -d' ' -f3); nt=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['control_ticks'])" "$(dirname "$f")/summary.json")
    ((to > nt)) || { echo "stand without walk inside the slot: $f (to $to, ticks $nt)"; exit 1; }; e=$((e + 1))
done
echo "$(date -Iseconds) slow-command lines ($SLOW m/s) in $k slot logs, stand lines in $ks, stands past the slot end $e" > slowcheck.txt
((k >= ${#l[@]})) || { echo "slow-command line missing ($k)"; exit 1; }
((ks == k + e)) || { echo "stand line missing ($ks of $k + $e)"; exit 1; }
echo "$(date -Iseconds) finished switch logs (${#l[@]})"
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_switch_report.py logs swnew switch.txt > l4.tmp 2>&1 && mv l4.tmp l4.txt || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest sh -c "python scripts/d129_handover.py swnew switch.txt > handover.txt && \
    python scripts/d129_restand_check.py 'swnew/sw_leg*' > restand_sw.txt && python scripts/d118_quality.py switch swnew switch.txt > quality.txt" || exit 1
L=$(grep '^L1' test.txt)
if grep -q '^CHECK FAIL' l4.txt; then v="CHECK FAIL"
elif [[ $L == "L1 만족 · L2 만족 · L3 만족" ]] && grep -q '^L4 만족' l4.txt; then v=PASS; else v=FAIL; fi
{ cat params.txt; echo; echo "R (보정 걷기)"; cat restand_a.txt; echo; echo "R (학생 로그)"; cat restand.txt; echo; echo "판정 개발 (설계 131 로그, 모델 L · C)"; cat dev.txt; echo; echo "판정 (모델 $MODEL)"; cat test.txt; echo
  echo "L4n (다시 세우기, 설계 120 선생, $STAND 초 서기 뒤 $SLOW m/s)"; cat l4.txt; echo
  echo "넘기기 낙상 (적기만 함)"; cat handover.txt; echo
  echo "다시 세우기 표 (바꾸기 로그, 적기만 함)"; cat restand_sw.txt; echo
  echo "바꾼 뒤 동작 품질"; cat quality.txt; echo "VERDICT $v"; } > report.txt
echo "$(date -Iseconds) finished report: $L $(grep '^L4 \|^CHECK' l4.txt | tr '\n' ' ') $(tail -1 handover.txt) VERDICT $v"
date -Iseconds > finished.txt
