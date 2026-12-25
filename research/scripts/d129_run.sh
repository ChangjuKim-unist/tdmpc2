#!/usr/bin/env bash
# Design 129 driver (gpu1 /mnt/newssd/cjkim/td/d129/run): the leg line of design 125 (walker R, model L decision T 75 a 0.85 m 1.02,
# hand-over to the design-120 per-leg teacher iteration 7496 with a 0.5 s stand and then 0.3 m/s) measured again with the operator
# re-stand (D129_RESTAND=1, d129_restand.py: every reset after a slot's first writes the first reset's joint state with zero joint
# speed) in the student logs and the switch logs. Fresh student leg logs leg{FR,FL,RR,RL}0 x n/0 x 12 (77001-77712).
# Checks: "restand" at the end of every truth.txt, the re-stand line in every slot log, R (d129_restand_check.py on the student logs),
# CHECK (d112_switch_report.py), teacher and stand/slow lines as design 125. Verdict: checks and L4n (mean walking falls after the
# switch <= 0.25 in all 8 cells). Written only: L1-L3, d129_handover.py (HANDOVER SHARE for rules 2/3), the re-stand table of the
# switch logs, quality (d118_quality.py switch), design 125's L4 table (old reset, other seeds). Slot locks shared (D54_LOCKDIR).
# Usage: d129_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
export D129_RESTAND=1
CAL=$td/d101/run/calib; D12=$td/d112/run; D20=$td/d120/run; D25=$td/d125/run
export SPEEDS="0.9 1.2"
SET="75 0.85 1.02"; IT=7496; SLOW=0.3; STAND=0.5
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
S="71 72 73 74 75 76"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d129_* scripts/d123_* scripts/d118_quality.py scripts/d112_* scripts/d106_teacher_log.py scripts/d107_log_job.sh scripts/d107_vary_log.py scripts/d107_seed_audit.py scripts/d108_seedcheck.py scripts/d100_collect_log.py scripts/d37_eval.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs swnew
echo "$(date -Iseconds) d129 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
for leg in FR FL RR RL; do d=$D20/d120_l_${leg}_p1_028_038/dr; [[ -s $d/rl/$(cat $d/rl_run.txt)/policies/policy_$IT.pt ]] || { echo "missing teacher $leg"; exit 1; }; done
echo "re-stand D129_RESTAND=1 in student and switch logs; teachers $D20/d120_l_{FR,FL,RR,RL}_p1_028_038 iteration $IT; hand-over D123_SLOW=$SLOW D123_STAND=$STAND; logs 77001-77712; setting $SET" > params.txt
# ---- fresh student logs with the re-stand, decisions ----
l=()
for x in "legFR0 77000 FR:0" "legFL0 77200 FL:0" "legRR0 77400 RR:0" "legRL0 77600 RL:0"; do read -r g b leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
printf '%s\n' "${l[@]}" > logs_b.txt
[[ $(ls -d logs/leg*_77???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || slot "${l[@]}"  # rerun: no slot calls when all are done
[[ $(ls -d logs/leg*_77???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 77001)" logs/legFR0_n_77001/s03/run.log || { echo "start variation check failed"; exit 1; }
for f in logs/leg*_77???/truth.txt; do grep -q " restand\$" "$f" || { echo "restand truth check failed $f"; exit 1; }; done
n=$(grep -l "D129 re-stand installed" logs/leg*_77???/s0[36]/run.log | wc -l)
((n == 2 * ${#l[@]})) || { echo "re-stand line missing in student logs ($n of $((2 * ${#l[@]})))"; exit 1; }
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d129_restand_check.py "logs/leg*_77???" > restand.tmp 2>&1 && mv restand.tmp restand.txt || exit 1
echo "$(date -Iseconds) $(tail -1 restand.txt)"
grep -q '^R ok' restand.txt || { echo "R failed"; exit 1; }
docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D12/logs:/lcal:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /lcal scores_test.npz "/run/logs:leg*_77???" > extract_test.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_trigger.py test "$SET" scores_test.npz switch.txt 2000 > test.tmp 2>&1 && mv test.tmp test.txt || exit 1
echo "$(date -Iseconds) finished decisions: $(grep -c '' switch.txt) right decisions of ${#l[@]}"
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
if grep -q '^CHECK FAIL' l4.txt; then v="CHECK FAIL"; elif grep -q '^L4 만족' l4.txt; then v=PASS; else v=FAIL; fi
{ cat params.txt; echo; echo "R (학생 로그)"; cat restand.txt; echo; cat test.txt; echo
  echo "L4n (다시 세우기, 설계 120 선생, $STAND 초 서기 뒤 $SLOW m/s)"; cat l4.txt; echo
  echo "넘기기 낙상 (적기만 함)"; cat handover.txt; echo
  echo "다시 세우기 표 (바꾸기 로그, 적기만 함)"; cat restand_sw.txt; echo
  echo "설계 125 (옛 리셋, 시드 98001-98712, 같은 방법; 짝 비교 아님)"; cat "$D25/l4_new.txt"; echo
  echo "바꾼 뒤 동작 품질"; cat quality.txt; echo "VERDICT $v"; } > report.txt
echo "$(date -Iseconds) finished report: $(grep '^L4 \|^CHECK' l4.txt | tr '\n' ' ') $(tail -1 handover.txt) VERDICT $v"
date -Iseconds > finished.txt
