#!/usr/bin/env bash
# Design 135 driver (gpu1 /mnt/newssd/cjkim/td/d135/run): design 134 rule 4 (K2A not met, the failing sessions went ALL -> G) ->
# a first-set ALL decision whose read size c is above 0.30 goes to the nominal policy (d127_route.py D135_ALL_NOMINAL=1); ALL with
# c <= 0.30 stays G (the size boundary of confirmed caps), so the design-132 session routes do not change. Everything else as design
# 134 stage I (leg decision on the first set first, then the design-132 cap line). Fresh true all-joint K_p sessions: K_p 0.35, 0.50,
# 0.75 (cap 1.0, plain reset), n 4 + 0 3 sessions each, design-132 layout with per-condition bases; K2A against the nominal policy
# under the same ALL fault (d134_k2a.py). Recorded arm: an ALL specialist d135_all (d105 pipeline with P_LEG 1: every reset an
# all-joint K_p scale U(0.30, 0.80) at the nominal cap, labelling speeds 0.3/0.6, 1000 PPO iterations, 6 DAgger rounds, 4 seeds,
# mixture seed base 1350), tested in every ALL cell. Seeds 70011-70896 (fresh), eval offset 73000 (fresh as an eval offset).
# Verdict: R (design-132 routes unchanged under the new rule) and K2A. Usage: d135_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
D14=$td/d114/run; D32=$td/d132/run; D33=$td/d133/run; D34=$td/d134/run; CAL=$td/d101/run/calib
export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
S="71 72 73 74 75 76" OFF=73000 NN=4 N0=3 NI=6 NO=6 TI=10 TO=10 KNOWN=0.36 READ=lb0.002
export D127_G=d128_g D100_REUSE="95 96 97 128 130 132 134" VOTE=3 D135_ALL_NOMINAL=1
CLASS="0.997 1.05 1000000000" LEGSET="50 0.85 1.02" KS="35 50 75"
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
MF=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4; ML=d122_t030_p4,d122_t030_p5,d122_t030_p6,d122_t030_p7
MN=d119_k099_p1,d119_k099_p2,d119_k099_p3,d119_k099_p4; MA=d135_all_p1,d135_all_p2,d135_all_p3,d135_all_p4
declare -A BN=([35]=70000 [50]=70300 [75]=70600) BZ=([35]=70150 [50]=70450 [75]=70750)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d135_* scripts/d134_* scripts/d133_* scripts/d132_* scripts/d128_* scripts/d127_* scripts/d117_* scripts/d116_* scripts/d114_* scripts/d112_* scripts/d110_handover.py scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d105_* scripts/d102_* scripts/d100_* scripts/d93_* scripts/d90_lib.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d71_* scripts/d66_* scripts/d54_slot_t.sh scripts/d53_legpatch.py > sources.sha256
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
echo "$(date -Iseconds) d135 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; done
for s in 4 5 6 7; do cpst d122 d122_t030_p$s; done
for s in 1 2 3 4; do for u in $S; do for p in d119_k099 d95_k028; do test -s checkpoints/students/${p}_p${s}_$u/params.pkl || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
python3 scripts/d128_threshold.py "$td/d117/run" 85000 > threshold.txt || { echo "threshold failed"; exit 1; }
RP=$(awk '/^THRESHOLD/ {print $2}' threshold.txt); [[ $RP == 0.721348 ]] || { echo "threshold changed: $RP"; exit 1; }
echo "design 135: route ALL with c > 0.30 -> nominal (D135_ALL_NOMINAL=1), ALL with c <= 0.30 -> G; leg decision model L $LEGSET first (design 133 calibration), cap line as design 132 (vote $VOTE, class $CLASS, threshold $RP); ALL K_p $KS sessions (n bases ${BN[35]} ${BN[50]} ${BN[75]}, 0 bases ${BZ[35]} ${BZ[50]} ${BZ[75]}, n $NN 0 $N0, ident $NI x $TI s, offset $NO x $TO s at $KNOWN with the ALL fault); eval offset $OFF; nominal d119_k099; recorded ALL specialist d135_all (P_LEG 1, ALL K_p U(0.30, 0.80), seed base 1350)" > params.txt
# ---- recorded arm: ALL specialist (training) alongside the logs ----
tr=(); for s in 1 2 3 4; do tr+=("scripts/d105_slotjob.sh none $s 0.28 0.38 d135_all_p$s $S"); done
printf '%s\n' "${tr[@]}" > train.txt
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
fl() { ls -d logs/pall*_70???/finished.txt 2>/dev/null | wc -l; }
ft() { local n=0; for s in 1 2 3 4; do [[ -s d135_all_p${s}_028_038/finished.txt ]] && n=$((n + 1)); done; echo $n; }
{ [[ $(ft) == 4 ]] || (export D105_PLEG=1.0 D105_KLEG=0.30,0.80 D105_LEGS=ALL D105_SPEEDS=0.3,0.6 D105_SEED_BASE=1350; slot "${tr[@]}"); } &
{ [[ $(fl) == ${#l[@]} ]] || slot "${l[@]}"; } &
wait
[[ $(fl) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
[[ $(ft) == 4 ]] || { echo "ALL specialist training unfinished"; exit 1; }
for s in 1 2 3 4; do
    t=d135_all_p${s}_028_038
    check d135_all_p$s $s 028_038 || exit 1
    for k in "D105 mixture attached: P_LEG 1.0, leg K_p scale U(0.3, 0.8)" "D105 legs \['ALL'\]"; do
        grep -q "$k" $t/dr/train.*.log && grep -q "$k" $t/dr/record.*.log || { echo "mixture check '$k' failed for $t"; exit 1; }
        for r in 1 6; do grep -q "$k" $t/dagger/collect/dagger/r$r/shared/run.*.log || { echo "collect check '$k' failed for $t round $r"; exit 1; }; done
    done
    for r in 1 6; do grep -q "D105 labelling speeds \[0.3,0.6\]" $t/dagger/collect/dagger/r$r/shared/run.*.log || { echo "speed check failed for $t round $r"; exit 1; }; done
done
echo "$(date -Iseconds) finished logs (${#l[@]}) and the ALL specialist (4 seeds)"
for f in logs/pall*/truth.txt; do grep -q " ALL:0\.[357][05] friction=0.5,add_mass=1.5,delay=1 \| ALL:0\.[357][05] none " "$f" || { echo "truth check failed $f"; exit 1; }; done
grep -q " restand" logs/pall*/truth.txt && { echo "re-stand found in plain-reset logs"; exit 1; }
seedcheck all || exit 1
# ---- scoring, identification, routing ----
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores_all.npz "/run/logs:pall*_70???" > extract_all.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D33/logs:/lcal:ro" -w /run simdist:latest \
    python scripts/d112_extract.py /calib /lcal /run/L_all.npz "/run/logs:pall*_70???" > extract_l.log 2>&1 || exit 1
[[ $(grep -c "calibration logs \['lcal.*_828" extract_l.log) == 8 ]] || { echo "calibration log lines (design 133 lcal) missing in extract_l.log"; exit 1; }
: > identification.txt
for K in $KS; do
    docker run --rm -e "D102_CLASS=$CLASS" -e D130_DROP06=/run/drop06.txt -e D132_VOTE=$VOTE -v "$root:/run" -w /run simdist:latest python scripts/d117_identify.py scores_all.npz identification_a$K.json 0.$K ${BN[$K]} ${BZ[$K]} $NN $N0 $NI $TI $NO $TO $KNOWN pall pall${K}o $READ >> identification.txt 2>&1 || exit 1
done
python3 scripts/d100_ranges.py "$td" 135 > ranges.txt || exit 1
python3 scripts/d127_route.py "$root" "$root/routed" > routes.txt || exit 1
echo "$(date -Iseconds) finished identification: $(tail -1 routes.txt)"
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d135 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d135_k* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
echo "$(date -Iseconds) finished retraining ($(grep -vc '^none$' retrain.txt) jobs)"
# ---- leg decision on the first sets; R (design-132 routes under the new rule; design-134 ALL sessions recorded) ----
docker run --rm -e "D108_SETTING=$CLASS $TI" -e D132_VOTE=$VOTE -e D130_CONFIRM_S03=1 -e "D134_LEG_SET=$LEGSET" -e D134_SESSIONS_OUT=/run/sessions_all.json -v "$root:/run" -w /run simdist:latest \
    sh -c "python scripts/d134_integrate.py /run/scores_all.npz /run/L_all.npz $(for K in $KS; do echo -n "/run/routed/identification_a$K.json "; done)" > integall.tmp 2>&1 && mv integall.tmp integall.txt || exit 1
mkdir -p rcheck
python3 scripts/d127_route.py "$D32" "$root/rcheck/d132" > rcheck/routes_d132_new.txt || exit 1
D135_ALL_NOMINAL= python3 scripts/d127_route.py "$D32" "$root/rcheck/d132_old" > rcheck/routes_d132_old.txt || exit 1
python3 scripts/d127_route.py "$D34" "$root/rcheck/d134" > rcheck/routes_d134_new.txt || exit 1
if cmp -s <(cut -d'|' -f2,8 rcheck/routes_d132_new.txt) <(cut -d'|' -f2,8 rcheck/routes_d132_old.txt); then R=만족; else R=불만족; fi
echo "R $R (design-132 session routes under the new rule equal the old ones: $(tail -1 rcheck/routes_d132_new.txt) vs $(tail -1 rcheck/routes_d132_old.txt)); design 134 ALL sessions now: $(tail -1 rcheck/routes_d134_new.txt)" > rcheck.txt
echo "$(date -Iseconds) $(cat rcheck.txt); leg decision $(grep '^SESSIONS' integall.txt)"
# ---- K2A tests under the ALL fault (D134_LEG), eval offset $OFF ----
for K in $KS; do
    t=()
    for c in n 0; do for u in 0 1 2 3 4 5; do
        t+=("scripts/d84_job.sh D84_MEMBERS=$MN D66_NUISANCE=$NUI a${K}_d119_k099_ens $c 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$MF D66_NUISANCE=$NUI a${K}_d95_k028_ens $c 1.00 $u $OFF"
            "scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI a${K}_d122_t030_ens $c 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$MA D66_NUISANCE=$NUI a${K}_d135_all_ens $c 1.00 $u $OFF"); done; done
    mapfile -t -O ${#t[@]} t < <(python3 scripts/d134_k2a.py jobs "$root" $OFF "$NUI" $K)
    printf '%s\n' "${t[@]}" > tests_a$K.txt
    D134_LEG=ALL:0.$K slot "${t[@]}"
    n=$(for x in "${t[@]}"; do set -- $x; echo "eval/$6/$7/$4_$5_s$8/finished.txt"; done | xargs ls 2>/dev/null | wc -l)
    ((n == ${#t[@]})) || { echo "missing tests a$K ($n of ${#t[@]})"; exit 1; }
    for x in "${t[@]}"; do set -- $x  # no pipe into grep -q (pipefail + SIGPIPE)
        grep -q "D134 evaluation K_p fault ALL:0.$K" eval/$6/$7/$4_$5_s$8/run.*.log || { echo "ALL fault line missing: eval/$6/$7/$4_$5_s$8"; exit 1; }; done
    docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=$RP" -v "$root:/run" -w /run/scripts simdist:latest python d127_guard.py /run a${K}_d128_g_ens $OFF /run a${K}_d95_k028_ens /run a${K}_d122_t030_ens 1.00 > guard_a$K.tmp 2>&1 && mv guard_a$K.tmp guard_a$K.txt || { echo "guard failed (a$K)"; exit 1; }
done
echo "$(date -Iseconds) finished tests"
docker run --rm -e D135_EXTRA=d135_all -v "$root:/run" -w /run/scripts simdist:latest python d134_k2a.py report /run $OFF /run/sessions_all.json > k2a.tmp 2>&1 && mv k2a.tmp k2a.txt || exit 1
K2A=$(grep -q "^K2A met" k2a.txt && echo 만족 || echo 불만족)
if [[ $R == 만족 && $K2A == 만족 ]]; then v=PASS; else v=FAIL; fi
echo "R $R · K2A $K2A · leg decision $(grep '^SESSIONS' integall.txt) VERDICT $v" > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
