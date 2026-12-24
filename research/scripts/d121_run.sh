#!/usr/bin/env bash
# Design 121 driver (gpu1 /mnt/newssd/cjkim/td/d121/run): design 119 (design 117 unchanged + routing of every outcome that is not a
# clear "none" or a confirmed "cap" to a fixed fallback ensemble) with a new fallback candidate (design 119 rule 2):
# F3 = d121_ka: cap DR U(0.28, 0.38) mixed 50/50 at every reset with an all-joint K_p scale U(0.30, 0.80) at the nominal cap
# (d105 pipeline, D105_LEGS=ALL, labelling speeds 0.3/0.6 as the deployed recipe, mixture seed base 1210, 1000 PPO iterations, 6 DAgger
# rounds), 4 seeds. Stage A (no new logs): train F3, test it at the four caps x n/0 on the design-117 evaluation seeds (offset 85000),
# d121_select.py picks F1 = U(0.28, 0.38) (d95_k028) or F3 by non-inferiority to the design-117 P; NONE -> stop. The nominal
# ensemble is design 119's d119_k099 (U(0.99, 1.00), copied). Stage B, fresh sessions: fault-free 24 and FL/RR K_p 0 12 per condition
# (88001-88512) for A and C; 28 cap sessions (BASE 89000/89400/89800/90200, second sets b + 50 + 10 k + j, offsets b + 100 + 10 k + j);
# eval offset 87000. Routing by d121_route.py (fallback key LO - 0.0001 so that F3 and the floor range d95_k028 keep separate lines).
# Slot locks shared (D54_LOCKDIR). Usage: D53_ITERS=1000 d121_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
D14=$td/d114/run
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
CAPS="0.30 0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=87000 NN=4 N0=3 NI=6 NO=6
CLASS="0.997 1.05 1000000000" TI=10 TO=10 KNOWN=0.36 READ=lb0.002
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A BASE=([0.30]=89000 [0.33]=89400 [0.36]=89800 [0.43]=90200)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER speeds $SPEEDS model F_V from d114 logs/v* (start-varied, 4 seeds per type) vary confirmation walk, size from 12 logs, routing to the stage-A fallback (F1 or F3 = d121_ka)" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d121_* scripts/d119_* scripts/d105_* scripts/leg_fault.py scripts/d117_* scripts/d116_* scripts/d114_* scripts/d111_* scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d102_* scripts/d101_* scripts/d100_* scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
seedcheck() {  # TAG
    docker run --rm -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit_$1.txt 2>&1 || { echo "seed audit failed"; return 1; }
    python3 scripts/d108_seedcheck.py < seed_audit_$1.txt > seedcheck_$1.txt || { echo "seed check failed: $(tail -1 seedcheck_$1.txt)"; return 1; }
    echo "$(date -Iseconds) $1 $(tail -1 seedcheck_$1.txt)"; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d121 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; done
for s in 1 2 3; do cpst d95 d95_t_p$s; cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; cpst d103 d98_t030_p$s; done
printf '0.30 d98_t030\n0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
echo "caps $CAPS bases 89000 89400 89800 90200 sessions n $NN 0 $N0 ident $NI x $TI s (student, speeds $SPEEDS, start variation) offset $NO x $TO s P36 known $KNOWN model F_V read $READ class $CLASS confirmation walk (second set b+50+10k+j), size from both sets floor 0.28, routing: not none and not confirmed cap -> fallback (stage A); nominal d119_k099 U(0.99, 1.00) (design 119) F3 d121_ka (cap U(0.28, 0.38) + ALL K_p U(0.30, 0.80), share 0.5, mixture seed base 1210) eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS free 88001-88124 legs 88201-88512" > params.txt
# ---- stage A: fallback candidate F3, development tests on the design-117 evaluation seeds ----
D17=$td/d117/run
if [[ ! -s select.txt ]]; then
    tr=(); for s in 1 2 3 4; do tr+=("scripts/d105_slotjob.sh none $s 0.28 0.38 d121_ka_p$s $S"); done
    printf '%s\n' "${tr[@]}" > train_a.txt
    (export D105_PLEG=0.5 D105_KLEG=0.30,0.80 D105_LEGS=ALL D105_SPEEDS=0.3,0.6 D105_SEED_BASE=1210; slot "${tr[@]}")
    for s in 1 2 3 4; do
        t=d121_ka_p${s}_028_038
        [[ -s $t/finished.txt ]] || { echo "retraining $t unfinished"; exit 1; }
        check d121_ka_p$s $s 028_038 || exit 1
        for k in "D105 mixture attached: P_LEG 0.5, leg K_p scale U(0.3, 0.8)" "D105 legs \['ALL'\]"; do
            grep -q "$k" $t/dr/train.*.log && grep -q "$k" $t/dr/record.*.log || { echo "mixture check '$k' failed for $t"; exit 1; }
            for r in 1 6; do grep -q "$k" $t/dagger/collect/dagger/r$r/shared/run.*.log || { echo "collect check '$k' failed for $t round $r"; exit 1; }; done
        done
        for r in 1 6; do grep -q "D105 labelling speeds \[0.3,0.6\]" $t/dagger/collect/dagger/r$r/shared/run.*.log || { echo "speed check failed for $t round $r"; exit 1; }; done
    done
    for s in 1 2 3 4; do for u in $S; do test -s checkpoints/students/d119_k099_p${s}_$u/params.pkl || { echo "missing nominal student d119_k099_p${s}_$u"; exit 1; }; done; done
    echo "$(date -Iseconds) finished training (fallback candidate F3)"
    ta=(); for cap in $CAPS; do for c in n 0; do for u in 0 1 2 3 4 5; do
        ta+=("scripts/d84_job.sh D84_MEMBERS=d121_ka_p1,d121_ka_p2,d121_ka_p3,d121_ka_p4 D66_NUISANCE=$NUI d121_ka_ens $c $cap $u 85000"); done; done; done
    printf '%s\n' "${ta[@]}" > tests_a.txt
    slot "${ta[@]}"
    n=$(ls -d eval/*/*/d121_ka_ens_*_s85000/finished.txt 2>/dev/null | wc -l)
    ((n == ${#ta[@]})) || { echo "missing stage A tests ($n of ${#ta[@]})"; exit 1; }
    docker run --rm -v "$root:/run" -v "$D17:/d17:ro" -w /run/scripts simdist:latest python d121_select.py /d17 /run 85000 > select.tmp 2>&1 && mv select.tmp select.txt || exit 1
fi
sel=$(grep '^SELECTED_FALLBACK' select.txt)
echo "$(date -Iseconds) stage A: $sel"
if [[ $sel == "SELECTED_FALLBACK NONE" ]]; then cp select.txt report.txt; echo "VERDICT STOP (stage A)" >> report.txt; date -Iseconds > finished.txt; exit 0; fi
export D119_FALLBACK=${sel#SELECTED_FALLBACK }
read -r FLO FHI FPRE <<< "$D119_FALLBACK"
echo "fallback $D119_FALLBACK" >> params.txt
# ---- stage B: logs ----
l=()
for x in "none 88000 24 ALL:1.0" "legFL0 88200 12 FL:0" "legRR0 88400 12 RR:0"; do read -r g b k leg <<< "$x"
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
slot "${l[@]}"
[[ $(ls logs/none_*_88???/finished.txt logs/leg*_88???/finished.txt logs/pcap*_89???/finished.txt logs/pcap*_90???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
seedcheck all || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores_free.npz "/run/logs:none_*_88???,legFL0_*_88???,legRR0_*_88???" > extract_free.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores.npz "/run/logs:pcap*_89???,pcap*_90???" > extract.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
read -r ca cm cn <<< "$CLASS"
docker run --rm -e "D108_SETTING=$ca $cm $cn $TI" -v "$root:/run" -w /run simdist:latest python scripts/d119_stage_a.py scores_free.npz 2000 > stage_a.tmp 2>&1 && mv stage_a.tmp stage_a.txt || exit 1
echo "$(date -Iseconds) $(grep '^A ' stage_a.txt) · $(grep '^C ' stage_a.txt | cut -d' ' -f1-2)"
: > identification.txt
for cap in $CAPS; do
    docker run --rm -e "D102_CLASS=$CLASS" -v "$root:/run" -w /run simdist:latest python scripts/d117_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
python3 scripts/d121_route.py "$root" "$root/routed" > routes.txt || exit 1
echo "$(date -Iseconds) finished identification: $(tail -1 routes.txt)"
python3 scripts/d100_ranges.py "$td" 121 > ranges.txt || exit 1
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d121 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d121_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d95_t d96_t036 d96_t043 d98_t030; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 scripts/d100_tests.py)
for p in $FPRE d119_k099; do for c in n 0; do for u in 0 1 2 3 4 5; do
    t+=("scripts/d84_job.sh D84_MEMBERS=${p}_p1,${p}_p2,${p}_p3,${p}_p4 D66_NUISANCE=$NUI ${p}_ens $c 1.00 $u $OFF"); done; done; done
if [[ $FPRE != d95_k028 ]]; then for cap in $CAPS; do for c in n 0; do for u in 0 1 2 3 4 5; do
    t+=("scripts/d84_job.sh D84_MEMBERS=${FPRE}_p1,${FPRE}_p2,${FPRE}_p3,${FPRE}_p4 D66_NUISANCE=$NUI ${FPRE}_ens $c $cap $u $OFF"); done; done; done; fi
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
n=$(ls -d eval/*/*/*_s$OFF/finished.txt 2>/dev/null | wc -l)
((n == ${#t[@]})) || { echo "missing tests ($n of ${#t[@]})"; exit 1; }
echo "$(date -Iseconds) finished tests"
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=설계 121 · 경로 나눔 (K2F)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run/routed /run/report_routed $OFF > report_routed.txt 2>&1
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=설계 121 · 경로 나눔 없이 (설계 117 꼴 K2, 적기만 함)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
python3 scripts/d116_safety.py > safety.txt 2>&1
docker run --rm -e "D119_FALLBACK=$D119_FALLBACK" -v "$root:/run" -w /run/scripts simdist:latest python d119_cost.py /run $OFF /run/stage_a.txt > cost.txt 2>&1
A=$(grep -q '^A met' stage_a.txt && echo 만족 || echo 불만족); C=$(grep -q '^C met' stage_a.txt && echo 만족 || echo 불만족)
V=$(grep -o 'V [^,]*' report_routed.txt | head -1 | cut -d' ' -f2); K=$(grep -o 'K2 [^)]*' report_routed.txt | head -1 | cut -d' ' -f2)
SS=$(grep -q '^S met' safety.txt && echo 만족 || echo 불만족)
if [[ $A == 만족 && $C == 만족 && $V == 만족 && $K == 만족 && $SS == 만족 ]]; then v=PASS; else v=FAIL; fi
echo "A $A · C $C · V $V · K2F $K · S $SS · (경로 없이 $(grep -o 'K2 [^)]*' report.txt | head -1)) VERDICT $v" > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
