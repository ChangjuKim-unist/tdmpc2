#!/usr/bin/env bash
# Design 137 driver (gpu1 /mnt/newssd/cjkim/td/d137/run): design 134 rule 6 (both held-out nuisances failed first on the leg line: h1 L2,
# h2 L1) -> stage A: the leg rule D setting is chosen again on the design-112 grid (d112_trigger.py dev, model L, design-112 constraints
# and order) from the development data of n (design 133: design-131 logs and design-133 test logs, both with the design-133 calibration)
# and of h1 and h2 (design 134 stage II, each with its own held-out calibration), the cells of h1 and h2 kept apart (D137_SEED_TAGS);
# SELECTED NONE -> stop (stage A). Stage B: the design-134 stage-II procedure at a third held-out nuisance h3 (friction 1.0, +1.0 kg,
# delay 0; inside the broad nuisance DR) with the chosen setting: calibration walks under h3, fault-free 24, legs 4 x 12 (re-stand),
# caps 0.30 / 0.36 / 0.43 x 4 sessions, switch logs; criteria A, C, L3, L2, L1, L4n (4 cells, D137_CELLS=4), V, K2F, S as design 134.
# The current route (design 136: first-set ALL with c > 0.30 -> ALL specialist d135_all, D136_ALL_ENS=1); the ALL specialist is also
# tested on every cap (recorded misrouting cost). Seeds 85001-85946, eval offset 82000. Usage: d137_run.sh
set -uo pipefail
H=h3
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
NUI="friction=1.0,add_mass=1.0,delay=0"; B=85000; OFF=82000
export D134_NUI_N=$NUI
D14=$td/d114/run; D20=$td/d120/run; D33=$td/d133/run; CAL101=$td/d101/run/calib
export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
export SPEEDS="0.9 1.2"
CAPS="0.30 0.36 0.43" S="71 72 73 74 75 76" NN=4 N0=0 NI=6 NO=6 TI=10 TO=10 KNOWN=0.36 READ=lb0.002
export D127_G=d128_g D100_REUSE="95 96 97 128 130 132 134 135 136" VOTE=3 D136_ALL_ENS=1
CLASS="0.997 1.05 1000000000" IT=7496 SLOW=0.3 STAND=0.5
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
MF=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4; ML=d122_t030_p4,d122_t030_p5,d122_t030_p6,d122_t030_p7
MN=d119_k099_p1,d119_k099_p2,d119_k099_p3,d119_k099_p4; MA=d135_all_p1,d135_all_p2,d135_all_p3,d135_all_p4
declare -A BASE=([0.30]=$((B + 400)) [0.36]=$((B + 600)) [0.43]=$((B + 800)))
echo "$D67_NDR" > ndr.txt; echo "test $NUI (held-out $H)" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d137* scripts/d134* scripts/d133_* scripts/d132_* scripts/d129_* scripts/d128_* scripts/d127_* scripts/d123_* scripts/d118_quality.py scripts/d117_* scripts/d116_* scripts/d114_* scripts/d112_* scripts/d110_handover.py scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d106_teacher_log.py scripts/d102_* scripts/d100_* scripts/d96_report.py scripts/d93_* scripts/d90_lib.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d71_* scripts/d66_* scripts/d54_slot_t.sh scripts/d53_legpatch.py scripts/d37_eval.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG [ITERS]
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + ${4:-$D53_ITERS})).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
cpdir() { [[ -s $2/$(basename "$1")/finished.txt ]] || cp -r "$1" "$2/"; }
mkdir -p checkpoints/students logs fcal calib lcal swnew
echo "$(date -Iseconds) d137 ($H) starting (nuisance $NUI, slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; done
for s in 1 2 3; do cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; cpst d103 d98_t030_p$s; done
for s in 4 5 6 7; do cpst d122 d122_t030_p$s; done
for s in 1 2 3 4; do cpst d135 d135_all_p$s; done
printf '0.30 d98_t030\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
for p in d95_k028 d119_k099 d96_broad d135_all; do for s in 1 2 3 4; do for u in $S; do test -s checkpoints/students/${p}_p${s}_$u/params.pkl || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
for leg in FR FL RR RL; do d=$D20/d120_l_${leg}_p1_028_038/dr; [[ -s $d/rl/$(cat $d/rl_run.txt)/policies/policy_$IT.pt ]] || { echo "missing teacher $leg"; exit 1; }; done
python3 scripts/d128_threshold.py "$td/d117/run" 85000 > threshold.txt || { echo "threshold failed"; exit 1; }
RP=$(awk '/^THRESHOLD/ {print $2}' threshold.txt); [[ $RP == 0.721348 ]] || { echo "threshold changed: $RP"; exit 1; }
echo "stage II $H: nuisance $NUI as condition n; calibration under $H (fcal v* $((B + 301))-$((B + 324)), calib nom/cap40/all75 names of design 101, lcal $((B + 331))-$((B + 338)) re-stand), clean calibration copied; fault-free $((B + 1))-$((B + 24)), legs $((B + 201))-$((B + 272)) re-stand, caps $CAPS bases ${BASE[0.30]} ${BASE[0.36]} ${BASE[0.43]} (n $NN sessions, ident $NI x $TI s, offset $NO x $TO s at $KNOWN); leg model L setting from stage A; cap line as design 132 (vote $VOTE, class $CLASS, threshold $RP, G = d128_g); teachers $D20 iteration $IT, D123_STAND $STAND, D123_SLOW $SLOW; eval offset $OFF" > params.txt
# ---- stage A: leg rule D setting from n + h1 + h2 (design-112 grid, model L) ----
if [[ ! -s dev.txt ]]; then
    docker run --rm -e D137_SEED_TAGS="29000-29999:h1,72000-72999:h2" -v "$D33:/d33:ro" -v "$td/d134h1/run:/h1:ro" -v "$td/d134h2/run:/h2:ro" -v "$root:/run" -w /run simdist:latest \
        python scripts/d112_trigger.py dev /d33/scores_dev.npz,/d33/scores_test.npz,/h1/L.npz,/h2/L.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || { echo "dev failed"; exit 1; }
fi
for c in h1 h2; do grep -q "legFR0·$c 12" dev.txt || { echo "development cells of $c missing"; exit 1; }; done
sel=$(grep '^SELECTED ' dev.txt)
echo "$(date -Iseconds) stage A: $sel"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; echo "VERDICT STOP (stage A)" | tee verdict.txt >> report.txt; date -Iseconds > finished.txt; exit 0; fi
LEGSET=${sel#SELECTED }
echo "stage A setting $LEGSET" >> params.txt
# ---- calibration walks under the held-out nuisance ----
for t in vnom vcap40 vall75; do for d in $D14/logs/${t}_0_487??; do cpdir "$d" fcal; done; done
for x in nom_0_8101 cap40_0_8102 all75_0_7803; do cpdir "$CAL101/$x" calib; done
for d in $D33/logs/lcal*_0_828??; do cpdir "$d" lcal; done
(($(ls -d fcal/v*_0_*/finished.txt | wc -l) == 12 && $(ls -d calib/*_0_*/finished.txt | wc -l) == 3 && $(ls -d lcal/lcal*_0_*/finished.txt | wc -l) == 8)) || { echo "clean calibration copies wrong"; exit 1; }
cf=(); cc=(); cl=()
for x in "vnom 300 1.0 ALL:1.0" "vcap40 310 0.4 ALL:1.0" "vall75 320 1.0 ALL:0.75"; do read -r t o al leg <<< "$x"
    for j in 1 2 3 4; do cf+=("scripts/d107_log_job.sh ${t}_n_$((B + o + j)) $al $((B + o + j)) n 70 $WALKER $leg"); done; done
cc+=("scripts/d100_log_job.sh nom_n_7901 1.0 7901 n 70 $WALKER ALL:1.0" "scripts/d100_log_job.sh cap40_n_7902 0.4 7902 n 70 $WALKER ALL:1.0"
     "scripts/d100_log_job.sh all75_n_7703 1.0 7703 n 70 $WALKER ALL:0.75")
sd=$((B + 330)); for leg in FR FL RR RL; do for j in 1 2; do sd=$((sd + 1)); cl+=("scripts/d107_log_job.sh lcal${leg}_n_$sd 1.0 $sd n 70 $WALKER $leg:0"); done; done
printf '%s\n' "${cf[@]}" "${cc[@]}" "${cl[@]}" > logs_calib.txt
nc() { echo $(($(ls -d fcal/v*_n_*/finished.txt 2>/dev/null | wc -l) + $(ls -d calib/*_n_*/finished.txt 2>/dev/null | wc -l) + $(ls -d lcal/lcal*_n_*/finished.txt 2>/dev/null | wc -l))); }
if [[ $(nc) != $((${#cf[@]} + ${#cc[@]} + ${#cl[@]})) ]]; then
    LOGROOT=fcal slot "${cf[@]}" & LOGROOT=calib slot "${cc[@]}" & LOGROOT=lcal D129_RESTAND=1 slot "${cl[@]}" & wait
fi
[[ $(nc) == $((${#cf[@]} + ${#cc[@]} + ${#cl[@]})) ]] || { echo "missing calibration logs"; exit 1; }
echo "$(date -Iseconds) finished calibration logs ($(nc))"
# ---- test logs ----
pl=(); rl=()
for j in $(seq 1 24); do pl+=("scripts/d107_log_job.sh none_n_$((B + j)) 1.0 $((B + j)) n 10 $WALKER ALL:1.0"); done
for x in "legFR0 200 FR:0" "legFL0 220 FL:0" "legRR0 240 RR:0" "legRL0 260 RL:0"; do read -r g o leg <<< "$x"
    for j in $(seq 1 12); do rl+=("scripts/d107_log_job.sh ${g}_n_$((B + o + j)) 1.0 $((B + o + j)) n 10 $WALKER $leg"); done; done
for cap in $CAPS; do b=${BASE[$cap]}
    for k in $(seq 1 $NN); do
        for j in $(seq 1 $NI); do pl+=("scripts/d107_log_job.sh pcap${cap#0.}_n_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) n $TI $WALKER"); done
        for j in $(seq 1 $NI); do q=$((b + 50 + 10 * k + j)); pl+=("scripts/d107_log_job.sh pcap${cap#0.}_n_$q $cap $q n $TI $WALKER"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); pl+=("scripts/d107_log_job.sh pcap${KNOWN#0.}_n_$o $KNOWN $o n $TO $WALKER"); done
    done; done
printf '%s\n' "${pl[@]}" "${rl[@]}" > logs.txt
for cap in $CAPS; do b=${BASE[$cap]}; for k in $(seq 1 $NN); do for j in $(seq 1 $NI); do echo "pcap${cap#0.}_n_$((b + 50 + 10 * k + j))"; done; done; done > drop06.txt
(($(wc -l < drop06.txt) == 3 * NN * NI)) || { echo "drop06 list wrong"; exit 1; }
nl() { ls -d logs/*/finished.txt 2>/dev/null | wc -l; }
if [[ $(nl) != $((${#pl[@]} + ${#rl[@]})) ]]; then slot "${pl[@]}" & D129_RESTAND=1 slot "${rl[@]}" & wait; fi
[[ $(nl) == $((${#pl[@]} + ${#rl[@]})) ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs ($(nl))"
for f in logs/*/truth.txt fcal/v*_n_*/truth.txt calib/*_n_*/truth.txt lcal/lcal*_n_*/truth.txt; do grep -q " $NUI " "$f" || { echo "nuisance truth check failed $f"; exit 1; }; done
for f in logs/leg*/truth.txt lcal/lcal*_n_*/truth.txt; do grep -q " restand\$" "$f" || { echo "restand truth check failed $f"; exit 1; }; done
grep -q " restand" logs/none_*/truth.txt logs/pcap*/truth.txt fcal/v*_n_*/truth.txt calib/*_n_*/truth.txt && { echo "re-stand found in plain-reset logs"; exit 1; }
if [[ $H == h1 ]]; then
    n=$(grep -l "condition: fractional delay 0.5 control steps" logs/*/s0[36]/run.log fcal/v*_n_*/s0[36]/run.log calib/*_n_*/s0[36]/run.log lcal/lcal*_n_*/s0[36]/run.log | wc -l)
    m=$(ls -d logs/*/s0[36] fcal/v*_n_*/s0[36] calib/*_n_*/s0[36] lcal/lcal*_n_*/s0[36] | wc -l)
    ((n == m)) || { echo "fractional delay line missing ($n of $m slot logs)"; exit 1; }
fi
docker run --rm -v "$root:/run" -w /run simdist:latest sh -c "python scripts/d129_restand_check.py 'logs/leg*' && python scripts/d129_restand_check.py 'lcal/lcal*_n_*'" > restand.tmp 2>&1 && mv restand.tmp restand.txt || exit 1
[[ $(grep -c '^R ok' restand.txt) == 2 ]] || { echo "R failed"; exit 1; }
docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
# ---- scoring ----
docker run --rm -v "$root:/run" -w /run simdist:latest sh -c \
    "python scripts/d114_extract.py /run/fcal /run/scores_free.npz '/run/logs:none_*,leg*' && python scripts/d114_extract.py /run/fcal /run/scores.npz '/run/logs:pcap*'" > extract.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d112_extract.py /run/calib /run/lcal /run/L.npz "/run/logs:none_*,leg*,pcap*" > extract_l.log 2>&1 || exit 1
grep -q "model F_V n A: .*vnom_n_$((B + 301))" extract.log || { echo "held-out F_V calibration not used"; exit 1; }
[[ $(grep -c "model n: .. calibration logs \['lcal.._n_${B:0:2}" extract_l.log) == 4 ]] || { echo "held-out leg calibration not used"; exit 1; }
echo "$(date -Iseconds) finished scoring"
# ---- cap line: identification, routing ----
: > identification.txt
for cap in $CAPS; do
    docker run --rm -e "D102_CLASS=$CLASS" -e D130_DROP06=/run/drop06.txt -e D132_VOTE=$VOTE -v "$root:/run" -w /run simdist:latest python scripts/d117_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} 0 $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
python3 scripts/d100_ranges.py "$td" 137 > ranges.txt || exit 1
python3 scripts/d127_route.py "$root" "$root/routed" > routes.txt || exit 1
echo "$(date -Iseconds) finished identification: $(tail -1 routes.txt)"
# ---- leg line (per log) and integration (sets, sessions) ----
docker run --rm -e D131_MODEL=L -v "$root:/run" -w /run simdist:latest python scripts/d112_trigger.py test "$LEGSET" L.npz switch.txt 2000 > test.tmp 2>&1 && mv test.tmp test.txt || exit 1
docker run --rm -e "D108_SETTING=$CLASS $TI" -e D132_VOTE=$VOTE -e D130_CONFIRM_S03=1 -e "D134_LEG_SET=$LEGSET" -e D134_SESSIONS_OUT=/run/sessions.json -v "$root:/run" -w /run simdist:latest \
    sh -c "python scripts/d134_integrate.py /run/scores_free.npz,/run/scores.npz /run/L.npz /run/routed/identification_0.30.json /run/routed/identification_0.36.json /run/routed/identification_0.43.json" > integ.tmp 2>&1 && mv integ.tmp integ.txt || exit 1
echo "$(date -Iseconds) decisions: $(grep '^L1' test.txt); $(grep '^A \|^C \|^L3 ' integ.txt | cut -d' ' -f1-3 | tr '\n' ' ')$(grep '^SESSIONS' integ.txt)"
# ---- retraining (new ranges only) ----
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d137 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
# ---- switch logs (re-stand) run alongside the retraining ----
sw=()
while read -r name leg s03 s06; do
    seed=${name##*_}
    sw+=("scripts/d112_switch_job.sh sw_$name 1.0 $seed n 10 $WALKER $D20/d120_l_${leg}_p1_028_038/dr $leg:0 $s03 $s06")
done < switch.txt
printf '%s\n' "${sw[@]}" > swnew.txt
nsw() { ls swnew/*/finished.txt 2>/dev/null | wc -l; }
{ if ((${#j[@]})); then slot "${j[@]}"; fi; } &
{ [[ $(nsw) == ${#sw[@]} ]] || LOGROOT=swnew D129_RESTAND=1 D106_ITER=$IT D123_SLOW=$SLOW D123_STAND=$STAND slot "${sw[@]}"; } &
wait
[[ $(nsw) == ${#sw[@]} ]] || { echo "missing switch logs"; exit 1; }
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d137_k* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d96_t036 d96_t043 d98_t030; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
echo "$(date -Iseconds) finished retraining ($(grep -vc '^none$' retrain.txt) jobs) and switch logs (${#sw[@]})"
for f in swnew/*/truth.txt; do
    grep -q "teacher:$D20/d120_l_[FR][RL]_p1_028_038/dr/[0-9_-]*/$IT vary" "$f" || { echo "teacher check failed $f"; exit 1; }
    grep -q " slow $SLOW stand $STAND restand\$" "$f" || { echo "slow/restand truth check failed $f"; exit 1; }
    grep -q " $NUI " "$f" || { echo "nuisance truth check failed $f"; exit 1; }
done
docker run --rm -e D137_CELLS=4 -v "$root:/run" -w /run simdist:latest python scripts/d112_switch_report.py logs swnew switch.txt > l4.tmp 2>&1 && mv l4.tmp l4.txt || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest sh -c "python scripts/d129_handover.py swnew switch.txt > handover.txt && \
    python scripts/d129_restand_check.py 'swnew/sw_leg*' > restand_sw.txt && python scripts/d118_quality.py switch swnew switch.txt > quality.txt" || exit 1
# ---- tests at the held-out nuisance (condition n), eval offset $OFF ----
mapfile -t t < <(NUI="$NUI" OFF=$OFF D96_CONDS=n python3 scripts/d100_tests.py)
for u in 0 1 2 3 4 5; do
    t+=("scripts/d84_job.sh D84_MEMBERS=$MF D66_NUISANCE=$NUI d95_k028_ens n 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI d122_t030_ens n 1.00 $u $OFF"
        "scripts/d84_job.sh D84_MEMBERS=$MN D66_NUISANCE=$NUI d119_k099_ens n 1.00 $u $OFF")
    for cap in $CAPS; do t+=("scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI d122_t030_ens n $cap $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$MA D66_NUISANCE=$NUI d135_all_ens n $cap $u $OFF"); done  # design 137: the ALL specialist on every cap (misrouting cost, recorded)
done
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
n=$(for x in "${t[@]}"; do set -- $x; echo "eval/$6/$7/$4_$5_s$8/finished.txt"; done | xargs ls 2>/dev/null | wc -l)  # the test list only (guard outputs share the offset)
((n == ${#t[@]})) || { echo "missing tests ($n of ${#t[@]})"; exit 1; }
echo "$(date -Iseconds) finished tests"
docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=$RP" -e D96_CONDS=n -v "$root:/run" -w /run/scripts simdist:latest python d127_guard.py /run d128_g_ens $OFF /run d95_k028_ens /run d122_t030_ens $CAPS 1.00 > guard.tmp 2>&1 && mv guard.tmp guard.txt || { echo "guard failed"; exit 1; }
docker run --rm -e "D96_CAPS=$CAPS" -e D96_CONDS=n -e "D96_TITLE=설계 137 · 보류 교란 $H · 경로 나눔 (K2F)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run/routed /run/report_routed $OFF > report_routed.txt 2>&1 || exit 1
D130_DROP06=drop06.txt D116_CAPS="$CAPS" python3 scripts/d116_safety.py > safety.txt 2>&1 || exit 1
yn() { grep -q "^$1 met" "$2" && echo 만족 || echo 불만족; }
A=$(yn A integ.txt); C=$(yn C integ.txt); L3=$(yn L3 integ.txt)
LL=$(grep '^L1' test.txt); L1=$(echo "$LL" | grep -q 'L1 만족' && echo 만족 || echo 불만족); L2=$(echo "$LL" | grep -q 'L2 만족' && echo 만족 || echo 불만족)
if grep -q '^CHECK FAIL' l4.txt; then L4=CHECKFAIL; else L4=$(grep -q '^L4 만족' l4.txt && echo 만족 || echo 불만족); fi
V=$(grep -o 'V [^,]*' report_routed.txt | head -1 | cut -d' ' -f2); K=$(grep -o 'K2 [^)]*' report_routed.txt | head -1 | cut -d' ' -f2)
grep -q "^SESSIONS fired 0 of $((3 * NN))\$" integ.txt && KS=만족 || KS=불만족
[[ $K == 만족 && $KS == 만족 ]] && KF=만족 || KF=불만족
SS=$(grep -q '^S met' safety.txt && echo 만족 || echo 불만족)
if [[ $L4 == CHECKFAIL ]]; then v="CHECK FAIL"
elif [[ $A == 만족 && $C == 만족 && $L3 == 만족 && $L1 == 만족 && $L2 == 만족 && $L4 == 만족 && $V == 만족 && $KF == 만족 && $SS == 만족 ]]; then v=PASS; else v=FAIL; fi
echo "$H (setting $LEGSET) A $A · C $C · L3 $L3 · L2 $L2 · L1 $L1 · L4n $L4 · V $V · K2F $KF (경로 $K, 다리 판정 없음 $KS) · S $SS VERDICT $v" > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
