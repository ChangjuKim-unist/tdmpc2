#!/usr/bin/env bash
# Design 132 driver (gpu1 /mnt/newssd/cjkim/td/d132/run): design 130 rule 2 (A not met) -> per-log vote (design 117 rule 3, widened
# from cap to any fault class and from 4 to 3 of 6): a first-set fault decision stands only if at least 3 of its 6 logs, each decided
# alone by the same rule, decide some fault class; otherwise "none" (D132_VOTE=3: d90_lib.decide_first via d100_identify.py for the
# sessions, d119_stage_a.py for criteria A and C). Second sets (confirmation) are decided without the vote.
# Everything else as design 130: second identification set walks only its 0.9 m/s slot (D130_DROP06 / D130_CONFIRM_S03), model F_V,
# class setting, size from both sets with floor 0.28, routing d127_route.py with G = d128_g. No stage A.
# Fresh seeds: free 68001-68124, legs 68201-68512, caps BASE 68600/69000/69400/71000 (up to 71336), eval offset 75000. Ranges reuse
# students of designs 95-97, 128 and 130 (D100_REUSE), new ones get the prefix d132_. Usage: d132_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
D14=$td/d114/run
export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
CAPS="0.30 0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=75000 NN=4 N0=3 NI=6 NO=6
export D127_G=d128_g D100_REUSE="95 96 97 128 130" VOTE=3
CLASS="0.997 1.05 1000000000" TI=10 TO=10 KNOWN=0.36 READ=lb0.002
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A BASE=([0.30]=68600 [0.33]=69000 [0.36]=69400 [0.43]=71000)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER speeds $SPEEDS model F_V from d114 logs/v* (start-varied, 4 seeds per type) vary confirmation walk at 0.9 m/s only (second-set s06 not walked), per-log vote on the first set (fault class needs 3 of 6 single-log faults), size from both sets, guarded fallback routing (d127_route.py, G = d128_g: d95_k028 until the first walking fall or shaky test, then d122_t030)" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d132_* scripts/d130_* scripts/d128_* scripts/d127_* scripts/d124_* scripts/d122_* scripts/d119_* scripts/d117_* scripts/d116_* scripts/d114_* scripts/d111_* scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d102_* scripts/d101_* scripts/d100_* scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG [ITERS]
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + ${4:-$D53_ITERS})).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
seedcheck() {  # TAG
    docker run --rm -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit_$1.txt 2>&1 || { echo "seed audit failed"; return 1; }
    python3 scripts/d108_seedcheck.py < seed_audit_$1.txt > seedcheck_$1.txt || { echo "seed check failed: $(tail -1 seedcheck_$1.txt)"; return 1; }
    echo "$(date -Iseconds) $1 $(tail -1 seedcheck_$1.txt)"; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d132 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; done
for s in 1 2 3; do cpst d95 d95_t_p$s; cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; cpst d103 d98_t030_p$s; done
printf '0.30 d98_t030\n0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
echo "caps $CAPS bases 68600 69000 69400 71000 sessions n $NN 0 $N0 ident $NI x $TI s (student, speeds $SPEEDS, start variation) offset $NO x $TO s P36 known $KNOWN model F_V read $READ class $CLASS per-log vote $VOTE of 6 (any fault class) confirmation walk (second set b+50+10k+j, 0.9 m/s slot only), size from both sets floor 0.28, routing: confirmed cap with c <= 0.30 or not none and not confirmed cap -> guarded fallback G (F1 d95_k028 U(0.28, 0.38) until the first test with a walking fall or a roll-pitch rate above the F1 threshold, then L d122_t030 U(0.28, 0.32) PPO seeds 4-7); nominal d119_k099 U(0.99, 1.00) (design 119) eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS free 68001-68124 legs 68201-68512" > params.txt
# ---- guard parts (no stage A in design 132) ----
D17=$td/d117/run; D22=$td/d122/run
ML=d122_t030_p4,d122_t030_p5,d122_t030_p6,d122_t030_p7
MF=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
for s in 4 5 6 7; do cpst d122 d122_t030_p$s; done
for s in 1 2 3 4; do for u in $S; do test -s checkpoints/students/d119_k099_p${s}_$u/params.pkl || { echo "missing nominal student d119_k099_p${s}_$u"; exit 1; }; done; done
python3 scripts/d128_threshold.py "$D17" 85000 > threshold.txt || { echo "threshold failed"; exit 1; }
RP=$(awk '/^THRESHOLD/ {print $2}' threshold.txt); [[ $RP == 0.721348 ]] || { echo "threshold changed: $RP"; exit 1; }
# ---- stage B: logs ----
l=()
for x in "none 68000 24 ALL:1.0" "legFL0 68200 12 FL:0" "legRR0 68400 12 RR:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
for cap in $CAPS; do for c in n 0; do
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) $c $TI $WALKER"); done
        for j in $(seq 1 $NI); do q=$((b + 50 + 10 * k + j)); l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$q $cap $q $c $TI $WALKER"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); l+=("scripts/d107_log_job.sh pcap${KNOWN#0.}_${c}_$o $KNOWN $o $c $TO $WALKER"); done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
for cap in $CAPS; do for c in n 0; do  # second-set logs: s06 (1.2 m/s) counts as not walked
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do for j in $(seq 1 $NI); do echo "pcap${cap#0.}_${c}_$((b + 50 + 10 * k + j))"; done; done
done; done > drop06.txt
(($(wc -l < drop06.txt) == 4 * (NN + N0) * NI)) || { echo "drop06 list wrong"; exit 1; }
slot "${l[@]}"
[[ $(ls logs/none_*_68???/finished.txt logs/leg*_68???/finished.txt logs/pcap*_68???/finished.txt logs/pcap*_69???/finished.txt logs/pcap*_71???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
seedcheck all || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores_free.npz "/run/logs:none_*_68???,legFL0_*_68???,legRR0_*_68???" > extract_free.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores.npz "/run/logs:pcap*_68???,pcap*_69???,pcap*_71???" > extract.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
read -r ca cm cn <<< "$CLASS"
docker run --rm -e "D108_SETTING=$ca $cm $cn $TI" -e D130_CONFIRM_S03=1 -e D132_VOTE=$VOTE -v "$root:/run" -w /run simdist:latest python scripts/d119_stage_a.py scores_free.npz 2000 > stage_a.tmp 2>&1 && mv stage_a.tmp stage_a.txt || exit 1
echo "$(date -Iseconds) $(grep '^A ' stage_a.txt) · $(grep '^C ' stage_a.txt | cut -d' ' -f1-2)"
: > identification.txt
for cap in $CAPS; do
    docker run --rm -e "D102_CLASS=$CLASS" -e D130_DROP06=/run/drop06.txt -e D132_VOTE=$VOTE -v "$root:/run" -w /run simdist:latest python scripts/d117_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
python3 scripts/d100_ranges.py "$td" 132 > ranges.txt || exit 1  # ranges.txt before the routing reads it (design 128 execution fix)
python3 scripts/d127_route.py "$root" "$root/routed" > routes.txt || exit 1
echo "$(date -Iseconds) finished identification: $(tail -1 routes.txt)"
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d132 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d132_k* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d95_t d96_t036 d96_t043 d98_t030; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 scripts/d100_tests.py)
for c in n 0; do for u in 0 1 2 3 4 5; do
    t+=("scripts/d84_job.sh D84_MEMBERS=$MF D66_NUISANCE=$NUI d95_k028_ens $c 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI d122_t030_ens $c 1.00 $u $OFF"
        "scripts/d84_job.sh D84_MEMBERS=d119_k099_p1,d119_k099_p2,d119_k099_p3,d119_k099_p4 D66_NUISANCE=$NUI d119_k099_ens $c 1.00 $u $OFF"); done; done
for cap in $CAPS; do for c in n 0; do for u in 0 1 2 3 4 5; do
    t+=("scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI d122_t030_ens $c $cap $u $OFF"); done; done; done
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
n=$(ls -d eval/*/*/*_s$OFF/finished.txt 2>/dev/null | wc -l)
((n == ${#t[@]})) || { echo "missing tests ($n of ${#t[@]})"; exit 1; }
echo "$(date -Iseconds) finished tests"
docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=$RP" -v "$root:/run" -w /run/scripts simdist:latest python d127_guard.py /run d128_g_ens $OFF /run d95_k028_ens /run d122_t030_ens $CAPS 1.00 > guard_b.tmp 2>&1 && mv guard_b.tmp guard_b.txt || { echo "guard failed (stage B)"; exit 1; }
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=설계 132 · 경로 나눔 (K2F)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run/routed /run/report_routed $OFF > report_routed.txt 2>&1
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=설계 132 · 경로 나눔 없이 (설계 117 꼴 K2, 적기만 함)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
D130_DROP06=drop06.txt python3 scripts/d116_safety.py > safety.txt 2>&1
for x in "G d128_g" "F1 d95_k028" "L d122_t030"; do read -r w p <<< "$x"; echo "## 대체 $w ($p)"
    docker run --rm -e "D119_FALLBACK=0.28 0.32 $p" -v "$root:/run" -w /run/scripts simdist:latest python d119_cost.py /run $OFF /run/stage_a.txt 2>&1; done > cost.txt
A=$(grep -q '^A met' stage_a.txt && echo 만족 || echo 불만족); C=$(grep -q '^C met' stage_a.txt && echo 만족 || echo 불만족)
V=$(grep -o 'V [^,]*' report_routed.txt | head -1 | cut -d' ' -f2); K=$(grep -o 'K2 [^)]*' report_routed.txt | head -1 | cut -d' ' -f2)
SS=$(grep -q '^S met' safety.txt && echo 만족 || echo 불만족)
if [[ $A == 만족 && $C == 만족 && $V == 만족 && $K == 만족 && $SS == 만족 ]]; then v=PASS; else v=FAIL; fi
echo "A $A · C $C · V $V · K2F $K · S $SS · (경로 없이 $(grep -o 'K2 [^)]*' report.txt | head -1)) VERDICT $v" > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
