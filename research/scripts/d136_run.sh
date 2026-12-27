#!/usr/bin/env bash
# Design 136 driver (gpu1 /mnt/newssd/cjkim/td/d136/run): design 135 rule addition 2 + rule 1 first branch (the ALL line was not solved:
# reference-invalid K_p 0.35 cells went to the nominal route; the recorded ALL specialist d135_all was non-inferior to the nominal in all
# 6 ALL cells with 4 vs 285 falls) -> a first-set ALL decision whose read size c is above 0.30 goes to the ALL specialist ensemble
# d135_all (d127_route.py D136_ALL_ENS=1; students copied from design 135, no new training); ALL with c <= 0.30 stays G. Everything
# else as design 135 (leg decision first, then the design-132 cap line). Fresh true all-joint K_p sessions K_p 0.35, 0.50, 0.75 (cap
# 1.0, plain reset), n 4 + 0 3 each, seeds 84011-84896, eval offset 74000. Verdict: R (design-132 routes unchanged), K2A, F (routed
# falls summed < nominal), VA (every session's routed policy within the design-103 V limits). Recorded: reference validity
# (d135_refcheck.py), the ALL specialist under the held-out nuisances h1/h2 at the three K_p, and on true caps 0.30/0.36/0.43 paired
# with design-132 tests (d136_extra.py). Usage: d136_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
D14=$td/d114/run; D32=$td/d132/run; D33=$td/d133/run; D34=$td/d134/run; D35=$td/d135/run; CAL=$td/d101/run/calib
export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
S="71 72 73 74 75 76" OFF=74000 NN=4 N0=3 NI=6 NO=6 TI=10 TO=10 KNOWN=0.36 READ=lb0.002
export D127_G=d128_g D100_REUSE="95 96 97 128 130 132 134 135" VOTE=3 D136_ALL_ENS=1
CLASS="0.997 1.05 1000000000" LEGSET="50 0.85 1.02" KS="35 50 75"
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
MF=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4; ML=d122_t030_p4,d122_t030_p5,d122_t030_p6,d122_t030_p7
MN=d119_k099_p1,d119_k099_p2,d119_k099_p3,d119_k099_p4; MA=d135_all_p1,d135_all_p2,d135_all_p3,d135_all_p4
declare -A BN=([35]=84000 [50]=84300 [75]=84600) BZ=([35]=84150 [50]=84450 [75]=84750)
H1="friction=0.8,add_mass=2.5,delay=0.5" H2="friction=0.4,add_mass=-0.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d136_* scripts/d135_* scripts/d134_* scripts/d133_* scripts/d132_* scripts/d128_* scripts/d127_* scripts/d117_* scripts/d116_* scripts/d114_* scripts/d112_* scripts/d110_handover.py scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d105_* scripts/d102_* scripts/d100_* scripts/d93_* scripts/d90_lib.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d71_* scripts/d66_* scripts/d54_slot_t.sh scripts/d53_legpatch.py > sources.sha256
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
echo "$(date -Iseconds) d136 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; done
for s in 4 5 6 7; do cpst d122 d122_t030_p$s; done
for s in 1 2 3 4; do cpst d135 d135_all_p$s; done
for s in 1 2 3 4; do for u in $S; do for p in d119_k099 d95_k028 d135_all; do test -s checkpoints/students/${p}_p${s}_$u/params.pkl || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
python3 scripts/d128_threshold.py "$td/d117/run" 85000 > threshold.txt || { echo "threshold failed"; exit 1; }
RP=$(awk '/^THRESHOLD/ {print $2}' threshold.txt); [[ $RP == 0.721348 ]] || { echo "threshold changed: $RP"; exit 1; }
echo "design 136: route ALL with c > 0.30 -> ALL specialist ensemble d135_all (D136_ALL_ENS=1; design-135 students), ALL with c <= 0.30 -> G; leg decision model L $LEGSET first (design 133 calibration), cap line as design 132 (vote $VOTE, class $CLASS, threshold $RP); ALL K_p $KS sessions (n bases ${BN[35]} ${BN[50]} ${BN[75]}, 0 bases ${BZ[35]} ${BZ[50]} ${BZ[75]}, n $NN 0 $N0, ident $NI x $TI s, offset $NO x $TO s at $KNOWN with the ALL fault); eval offset $OFF; nominal d119_k099; recorded: held-out h1 $H1, h2 $H2 at the ALL faults; true caps 0.30/0.36/0.43 at offset 75000" > params.txt
l=()
for K in $KS; do for c in n 0; do
    if [[ $c == n ]]; then b=${BN[$K]}; ns=$NN; else b=${BZ[$K]}; ns=$N0; fi
    for k in $(seq 1 $ns); do
        for j in $(seq 1 $NI); do l+=("scripts/d107_log_job.sh pall${K}_${c}_$((b + 10 * k + j)) 1.0 $((b + 10 * k + j)) $c $TI $WALKER ALL:0.$K"); done
        for j in $(seq 1 $NI); do q=$((b + 50 + 10 * k + j)); l+=("scripts/d107_log_job.sh pall${K}_${c}_$q 1.0 $q $c $TI $WALKER ALL:0.$K"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); l+=("scripts/d107_log_job.sh pall${K}o36_${c}_$o $KNOWN $o $c $TO $WALKER ALL:0.$K"); done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
for K in $KS; do for c in n 0; do
    if [[ $c == n ]]; then b=${BN[$K]}; ns=$NN; else b=${BZ[$K]}; ns=$N0; fi
    for k in $(seq 1 $ns); do for j in $(seq 1 $NI); do echo "pall${K}_${c}_$((b + 50 + 10 * k + j))"; done; done
done; done > drop06.txt
(($(wc -l < drop06.txt) == 3 * (NN + N0) * NI)) || { echo "drop06 list wrong"; exit 1; }
fl() { ls -d logs/pall*_84???/finished.txt 2>/dev/null | wc -l; }
[[ $(fl) == ${#l[@]} ]] || slot "${l[@]}"
[[ $(fl) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
for f in logs/pall*/truth.txt; do grep -q " ALL:0\.[357][05] friction=0.5,add_mass=1.5,delay=1 \| ALL:0\.[357][05] none " "$f" || { echo "truth check failed $f"; exit 1; }; done
grep -q " restand" logs/pall*/truth.txt && { echo "re-stand found in plain-reset logs"; exit 1; }
seedcheck all || exit 1
# ---- scoring, identification, routing ----
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores_all.npz "/run/logs:pall*_84???" > extract_all.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D33/logs:/lcal:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /lcal /run/L_all.npz "/run/logs:pall*_84???" > extract_l.log 2>&1 || exit 1
[[ $(grep -c "calibration logs \['lcal.*_828" extract_l.log) == 8 ]] || { echo "calibration log lines (design 133 lcal) missing in extract_l.log"; exit 1; }
: > identification.txt
for K in $KS; do
    docker run --rm -e "D102_CLASS=$CLASS" -e D130_DROP06=/run/drop06.txt -e D132_VOTE=$VOTE -v "$root:/run" -w /run simdist:latest python scripts/d117_identify.py scores_all.npz identification_a$K.json 0.$K ${BN[$K]} ${BZ[$K]} $NN $N0 $NI $TI $NO $TO $KNOWN pall pall${K}o $READ >> identification.txt 2>&1 || exit 1
done
python3 scripts/d100_ranges.py "$td" 136 > ranges.txt || exit 1
python3 scripts/d127_route.py "$root" "$root/routed" > routes.txt || exit 1
echo "$(date -Iseconds) finished identification: $(tail -1 routes.txt)"
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d136 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d136_k* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
echo "$(date -Iseconds) finished retraining ($(grep -vc '^none$' retrain.txt) jobs)"
# ---- leg decision on the first sets; R (design-132 routes under the new rule; design-134 ALL sessions recorded) ----
docker run --rm -e "D108_SETTING=$CLASS $TI" -e D132_VOTE=$VOTE -e D130_CONFIRM_S03=1 -e "D134_LEG_SET=$LEGSET" -e D134_SESSIONS_OUT=/run/sessions_all.json -v "$root:/run" -w /run simdist:latest \
    sh -c "python scripts/d134_integrate.py /run/scores_all.npz /run/L_all.npz $(for K in $KS; do echo -n "/run/routed/identification_a$K.json "; done)" > integall.tmp 2>&1 && mv integall.tmp integall.txt || exit 1
mkdir -p rcheck
python3 scripts/d127_route.py "$D32" "$root/rcheck/d132" > rcheck/routes_d132_new.txt || exit 1
D136_ALL_ENS= python3 scripts/d127_route.py "$D32" "$root/rcheck/d132_old" > rcheck/routes_d132_old.txt || exit 1
python3 scripts/d127_route.py "$D34" "$root/rcheck/d134" > rcheck/routes_d134_new.txt || exit 1
python3 scripts/d127_route.py "$D35" "$root/rcheck/d135" > rcheck/routes_d135_new.txt || exit 1
if cmp -s <(cut -d'|' -f2,8 rcheck/routes_d132_new.txt) <(cut -d'|' -f2,8 rcheck/routes_d132_old.txt); then R=만족; else R=불만족; fi
echo "R $R (design-132 session routes under the new rule equal the old ones: $(tail -1 rcheck/routes_d132_new.txt) vs $(tail -1 rcheck/routes_d132_old.txt)); design 134 ALL sessions now: $(tail -1 rcheck/routes_d134_new.txt); design 135 ALL sessions now: $(tail -1 rcheck/routes_d135_new.txt)" > rcheck.txt
echo "$(date -Iseconds) $(cat rcheck.txt); leg decision $(grep '^SESSIONS' integall.txt)"
# ---- K2A tests under the ALL fault (D134_LEG), eval offset $OFF ----
for K in $KS; do
    t=()
    for c in n 0; do for u in 0 1 2 3 4 5; do
        t+=("scripts/d84_job.sh D84_MEMBERS=$MN D66_NUISANCE=$NUI a${K}_d119_k099_ens $c 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$MF D66_NUISANCE=$NUI a${K}_d95_k028_ens $c 1.00 $u $OFF"
            "scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI a${K}_d122_t030_ens $c 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$MA D66_NUISANCE=$NUI a${K}_d135_all_ens $c 1.00 $u $OFF"); done; done
    for u in 0 1 2 3 4 5; do for h in 1 2; do  # recorded: held-out nuisances (condition label n)
        hn=H$h; t+=("scripts/d84_job.sh D84_MEMBERS=$MN D66_NUISANCE=${!hn} h${h}a${K}_d119_k099_ens n 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$MA D66_NUISANCE=${!hn} h${h}a${K}_d135_all_ens n 1.00 $u $OFF"); done; done
    mapfile -t -O ${#t[@]} t < <(python3 scripts/d134_k2a.py jobs "$root" $OFF "$NUI" $K)
    printf '%s\n' "${t[@]}" > tests_a$K.txt
    D134_LEG=ALL:0.$K slot "${t[@]}"
    n=$(for x in "${t[@]}"; do set -- $x; echo "eval/$6/$7/$4_$5_s$8/finished.txt"; done | xargs ls 2>/dev/null | wc -l)
    ((n == ${#t[@]})) || { echo "missing tests a$K ($n of ${#t[@]})"; exit 1; }
    for x in "${t[@]}"; do set -- $x  # no pipe into grep -q (pipefail + SIGPIPE)
        grep -q "D134 evaluation K_p fault ALL:0.$K" eval/$6/$7/$4_$5_s$8/run.*.log || { echo "ALL fault line missing: eval/$6/$7/$4_$5_s$8"; exit 1; }; done
    docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=$RP" -v "$root:/run" -w /run/scripts simdist:latest python d127_guard.py /run a${K}_d128_g_ens $OFF /run a${K}_d95_k028_ens /run a${K}_d122_t030_ens 1.00 > guard_a$K.tmp 2>&1 && mv guard_a$K.tmp guard_a$K.txt || { echo "guard failed (a$K)"; exit 1; }
done
t=()  # recorded: the ALL specialist on true caps (no ALL fault), design-132 eval offset 75000
for cap in 0.30 0.36 0.43; do for c in n 0; do for u in 0 1 2 3 4 5; do t+=("scripts/d84_job.sh D84_MEMBERS=$MA D66_NUISANCE=$NUI d135_all_ens $c $cap $u 75000"); done; done; done
printf '%s\n' "${t[@]}" > tests_cap.txt
D134_LEG= slot "${t[@]}"
n=$(for x in "${t[@]}"; do set -- $x; echo "eval/$6/$7/$4_$5_s$8/finished.txt"; done | xargs ls 2>/dev/null | wc -l)
((n == ${#t[@]})) || { echo "missing cap tests ($n of ${#t[@]})"; exit 1; }
for x in "${t[@]}"; do set -- $x; grep -q "D134 evaluation K_p fault" eval/$6/$7/$4_$5_s$8/run.*.log && { echo "ALL fault line in a cap test: eval/$6/$7/$4_$5_s$8"; exit 1; }; done
echo "$(date -Iseconds) finished tests"
docker run --rm -e D135_EXTRA=d135_all -e D136_FV=1 -v "$root:/run" -w /run/scripts simdist:latest python d134_k2a.py report /run $OFF /run/sessions_all.json > k2a.tmp 2>&1 && mv k2a.tmp k2a.txt || exit 1
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d135_refcheck.py /run $OFF > refcheck.tmp 2>&1 && mv refcheck.tmp refcheck.txt || exit 1
docker run --rm -v "$root:/run" -v "$D32:/d132:ro" -w /run/scripts simdist:latest python d136_extra.py /run $OFF /d132 > extra.tmp 2>&1 && mv extra.tmp extra.txt || exit 1
K2A=$(grep -q "^K2A met" k2a.txt && echo 만족 || echo 불만족)
F=$(grep -q "^F met" k2a.txt && echo 만족 || echo 불만족)
VA=$(grep -q "^VA met" k2a.txt && echo 만족 || echo 불만족)
if [[ $R == 만족 && $K2A == 만족 && $F == 만족 && $VA == 만족 ]]; then v=PASS; else v=FAIL; fi
echo "R $R · K2A $K2A · F $F · VA $VA · leg decision $(grep '^SESSIONS' integall.txt) · $(tail -1 refcheck.txt) VERDICT $v" > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
