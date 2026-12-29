#!/usr/bin/env bash
# Design 140 per-condition driver (gpu1 /mnt/newssd/cjkim/td/d140/c_NAME, scripts copied by d140_run.sh): the frozen method end to end
# under one nuisance condition (d140_lib.py tables), every fault one session, every arm on the same evaluation seeds.
# Stage ident: calibration walks (copied, or new under the condition), first-set logs (re-stand), fixed arms (nominal, broad, oracle;
#   re-stand), scoring (F_V d114_extract, model L d112_extract), identification with lazy second set / offset walk (D140_LAZY), the
#   leg decision of every session (d134_integrate, D134_LEG_SET), the second set and offset logs the sessions need, scoring and
#   identification again, harness checks (seeds distinct, re-stand, truth), ranges (d100_ranges, new prefix d140_) -> ident_done.txt.
# Stage test (after d140_run.sh trained the new ranges): routes (d127_route, D136_ALL_ENS=1, G = d128_g), the method's routed
#   policy evaluations (+ F1 and L for G, composed by d127_guard), evaluation checks, cells.json (d140_cell.py) -> test_done.txt.
# Design 141 options (defaults = design 140): D140_SEED_BASE, D140_OFF, D140_ARMS (fixed arms), D140_CAL_FROM (copy a new condition's
#   calibration walks from DIR/c_NAME), D140_REUSE / D140_NEW (range runs).
# Usage: d140_cond.sh NAME ident|test
set -uo pipefail
NAME=$1; STAGE=$2
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>"driver_$STAGE.lock"; flock -n 9 || { echo "driver $STAGE already running"; exit 1; }
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=$td/d107/run
read -r I C SET CALSRC NUI <<< "$(python3 scripts/d140_lib.py cond "$NAME")"
[[ $NUI == - ]] && NUI=
export D134_NUI_N=$NUI D140_NUI=$NUI SPEEDS="0.9 1.2" D127_G=d128_g D136_ALL_ENS=1
OFF=${D140_OFF:-140000}; D14=$td/d114/run; D20=$td/d120/run; D33=$td/d133/run; CAL101=$td/d101/run/calib
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
CLASS="0.997 1.05 1000000000" VOTE=3 READ=lb0.002 LEGSET="50 0.85 1.02" RP=0.721348 TI=10
done_job() {  # the job's output is already finished (the job would only skip; filtered before it waits for a slot, for reruns)
    case "$(basename "$1")" in
        d100_log_job.sh|d107_log_job.sh) [[ -s ${LOGROOT:-logs}/$2/finished.txt ]];;
        d140_ev_job.sh) [[ -s eval/$6/$8/$3_$5_s$9/finished.txt && -s eval/$6/$8/$3_$5_s$9/planner_eval.json ]];;
        *) false;;
    esac
}
slot() { for x in "$@"; do done_job $x || echo "$x"; done | xargs -r -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in 71 72 73 74 75 76; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students; cp -rl "$td/$1/run/checkpoints/students/$2_$u" checkpoints/students/ 2> /dev/null || cp -r "$td/$1/run/checkpoints/students/$2_$u" checkpoints/students/; }; done; }
cpdir() { [[ -s $2/$(basename "$1")/finished.txt ]] || cp -r "$1" "$2/"; }
dk() { docker run --rm -e D130_DROP06=/run/drop06.txt -e "D140_SEED_BASE=${D140_SEED_BASE:-}" -e "D140_ARMS=${D140_ARMS:-nominal broad oracle}" -v "$root:/run" -w /run simdist:latest "$@"; }
log() { echo "$(date -Iseconds) $NAME: $*"; }
ident() {  # identification_CELL.json for every fault (lazy second set and offset walk)
    : > identification.txt
    while read -r cell true bn b0 nn n0 ipre opre; do
        docker run --rm -e D140_LAZY=1 -e "D102_CLASS=$CLASS" -e D130_DROP06=/run/drop06.txt -e D132_VOTE=$VOTE -v "$root:/run" -w /run simdist:latest \
            python scripts/d117_identify.py scores.npz "identification_$cell.json" "$true" "$bn" "$b0" "$nn" "$n0" 6 $TI 6 $TI 0.36 "$ipre" "$opre" $READ >> identification.txt 2>&1 || return 1
    done < <(python3 scripts/d140_lib.py idargs "$NAME")
    [[ $(ls identification_*.json | wc -l) == 12 ]]
}
score() {
    dk sh -c "python scripts/d114_extract.py /run/fcal /run/scores.npz '/run/logs:*' && python scripts/d112_extract.py /run/calib /run/lcal /run/L.npz '/run/logs:*'" > extract.log 2>&1 || return 1
    local fc lc
    case $CALSRC in std) fc=$([[ $C == n ]] && echo 486 || echo 487); lc=828;; d134h1) fc=293; lc=293;; d134h2) fc=723; lc=723;; new) fc=$((1700 + I)); lc=$((1700 + I));; esac
    grep -q "model F_V $C A: .*vnom_${C}_$fc" extract.log || { echo "F_V calibration of $C not used"; return 1; }
    [[ $(grep -c "model $C: .. calibration logs \['lcal.._${C}_$lc" extract.log) == 4 ]] || { echo "leg calibration of $C not used"; return 1; }
}
integ() {  # leg decisions of the sessions -> integ_$1.txt, sessions_$1.json
    docker run --rm -e "D108_SETTING=$CLASS $TI" -e D132_VOTE=$VOTE -e D130_CONFIRM_S03=1 -e "D134_LEG_SET=$LEGSET" -e D130_DROP06=/run/drop06.txt \
        -e "D134_SESSIONS_OUT=/run/sessions_$1.json" -v "$root:/run" -w /run simdist:latest \
        sh -c "python scripts/d134_integrate.py /run/scores.npz /run/L.npz $(ls identification_*.json | sed 's|^|/run/|' | tr '\n' ' ')" > "integ_$1.txt" 2>&1 < /dev/null
}
if [[ $STAGE == ident ]]; then
    log "ident starting (index $I, letter $C, set $SET, calibration $CALSRC, nuisance ${NUI:-none}, eval offset $OFF)"
    mkdir -p checkpoints/students logs fcal calib lcal eval
    [[ -e drop06.txt ]] || : > drop06.txt
    for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; cpst d135 d135_all_p$s; done
    for s in 1 2 3; do cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; cpst d103 d98_t030_p$s; cpst d95 d95_t_p$s; done
    for s in 4 5 6 7; do cpst d122 d122_t030_p$s; done
    for p in d95_k028_p1 d95_k028_p4 d96_broad_p4 d119_k099_p4 d135_all_p4 d96_t036_p3 d96_t043_p3 d98_t030_p3 d95_t_p3 d122_t030_p7; do
        test -s "checkpoints/students/${p}_76/params.pkl" || { echo "missing student $p"; exit 1; }; done
    for leg in FR FL RR RL; do d=$D20/d120_l_${leg}_p1_028_038/dr; [[ -s $d/rl/$(cat $d/rl_run.txt)/policies/policy_7496.pt ]] || { echo "missing teacher $leg"; exit 1; }; done
    printf '0.30 d98_t030\n0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt; echo "0.28 1.00 d96_broad" > broad.txt
    # ---- calibration: clean (condition 0) copies always; condition n copied (std, d134h1, d134h2) or walked (new) ----
    for d in $D14/logs/v*_0_487??; do cpdir "$d" fcal; done
    for x in nom_0_8101 cap40_0_8102 all75_0_7803; do cpdir "$CAL101/$x" calib; done
    for d in $D33/logs/lcal*_0_828??; do cpdir "$d" lcal; done
    case $CALSRC in
        std) for d in $D14/logs/v*_n_486??; do cpdir "$d" fcal; done; for x in nom_n_7901 cap40_n_7902 all75_n_7703; do cpdir "$CAL101/$x" calib; done
             for d in $D33/logs/lcal*_n_828??; do cpdir "$d" lcal; done;;
        d134h1|d134h2) for d in $td/$CALSRC/run/fcal/v*_n_*; do cpdir "$d" fcal; done; for d in $td/$CALSRC/run/calib/*_n_*; do cpdir "$d" calib; done
             for d in $td/$CALSRC/run/lcal/lcal*_n_*; do cpdir "$d" lcal; done;;
    esac
    if [[ -n ${D140_CAL_FROM:-} && $CALSRC == new ]]; then  # design 141: the condition's calibration walks from an earlier run (same nuisance)
        for s in fcal calib lcal; do for d in "$D140_CAL_FROM/c_$NAME/$s/"*_n_*; do cpdir "$d" $s; done; done
    fi
    mapfile -t CJ < <(python3 scripts/d140_lib.py calib "$NAME" $WALKER)
    mapfile -t P1 < <(python3 scripts/d140_lib.py phase1 "$NAME" $WALKER)
    mapfile -t FX < <(python3 scripts/d140_lib.py fixed "$NAME" $OFF $D20)
    printf '%s\n' "${P1[@]}" > logs_phase1.txt; printf '%s\n' "${FX[@]}" > evals_fixed.txt
    sub() { for x in "${CJ[@]}"; do [[ ${x%% *} == "$1" ]] && echo "${x#* }"; done; }
    { D129_RESTAND=1 slot "${P1[@]}"; } &
    { slot "${FX[@]}"; } &
    if [[ $CALSRC == new ]]; then
        mapfile -t CF < <(sub fcal); mapfile -t CC < <(sub calib); mapfile -t CL < <(sub lcal)
        printf '%s\n' "${CF[@]}" "${CC[@]}" "${CL[@]}" > logs_calib.txt
        { LOGROOT=fcal slot "${CF[@]}"; } & { LOGROOT=calib slot "${CC[@]}"; } & { LOGROOT=lcal D129_RESTAND=1 slot "${CL[@]}"; } &
    fi
    wait
    (($(ls -d fcal/v*_n_*/finished.txt | wc -l) == 12 && $(ls -d fcal/v*_0_*/finished.txt | wc -l) == 12 && $(ls -d calib/*/finished.txt | wc -l) == 6 \
        && $(ls -d lcal/lcal*_n_*/finished.txt | wc -l) == 8 && $(ls -d lcal/lcal*_0_*/finished.txt | wc -l) == 8)) || { echo "calibration logs wrong"; exit 1; }
    if [[ $CALSRC == new ]]; then
        for f in fcal/v*_n_*/truth.txt calib/*_n_*/truth.txt lcal/lcal*_n_*/truth.txt; do grep -q " $NUI " "$f" || { echo "calibration nuisance check failed $f"; exit 1; }; done
        for f in lcal/lcal*_n_*/truth.txt; do grep -q " restand\$" "$f" || { echo "calibration restand check failed $f"; exit 1; }; done
    fi
    n=$(for x in "${P1[@]}"; do set -- $x; echo "logs/$2/finished.txt"; done | xargs -r ls 2>/dev/null | wc -l)
    ((n == ${#P1[@]})) || { echo "missing first-set logs ($n of ${#P1[@]})"; exit 1; }
    log "finished calibration and first-set logs ($n), fixed arms $(ls -d eval/*/*/*_s$OFF/finished.txt 2>/dev/null | wc -l) of ${#FX[@]}"
    # ---- phase 1: scoring, identification, leg decisions ----
    score || exit 1
    ident || { echo "identification (phase 1) failed"; exit 1; }
    integ 1 || { echo "integrate (phase 1) failed"; exit 1; }
    cp sessions_1.json sessions1.json || exit 1
    grep -q "^SESSIONS fired" integ_1.txt || { echo "no session line"; exit 1; }
    # ---- phase 2: second set and offset walk where the sessions need them ----
    mapfile -t P2 < <(python3 scripts/d140_lib.py phase2 "$NAME" $WALKER sessions1.json)
    printf '%s\n' "${P2[@]:-none}" > logs_phase2.txt
    if ((${#P2[@]})); then D129_RESTAND=1 slot "${P2[@]}"; fi
    n=$(for x in "${P2[@]:-}"; do [[ -n $x ]] && { set -- $x; echo "logs/$2/finished.txt"; }; done | xargs -r ls 2>/dev/null | wc -l)
    ((n == ${#P2[@]})) || { echo "missing phase-2 logs ($n of ${#P2[@]})"; exit 1; }
    score || exit 1
    ident || { echo "identification (final) failed"; exit 1; }
    integ 2 || { echo "integrate (final) failed"; exit 1; }
    cp sessions_2.json sessions.json || exit 1
    cmp -s sessions1.json sessions.json || { echo "leg decisions changed between passes"; exit 1; }
    log "identification: $(grep -c '' logs_phase2.txt) phase-2 lines; $(grep '^SESSIONS' integ_2.txt)"
    # ---- harness checks ----
    python3 scripts/d140_check.py logs "$NAME" > check_logs.txt || { cat check_logs.txt; exit 1; }
    docker run --rm -e D107_PARTIAL=1 -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
    python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
    dk python scripts/d129_restand_check.py 'logs/*' > restand.txt 2>&1 || { echo "restand check failed"; exit 1; }
    grep -q '^R ok' restand.txt || { echo "R failed"; exit 1; }
    D100_REUSE="${D140_REUSE:-95 96 97 128 130 132 134h1 140}" python3 scripts/d100_ranges.py "$td" "${D140_NEW:-140}" > ranges.txt || exit 1
    python3 scripts/d140_lib.py needed "$NAME" sessions.json > needed.txt || exit 1
    log "checks: $(cat check_logs.txt) · $(tail -1 seedcheck.txt) · $(grep '^R ok' restand.txt | head -1); ranges used $(awk '{print $2}' needed.txt | tr '\n' ' ')"
    date -Iseconds > ident_done.txt
    exit 0
fi
[[ $STAGE == test ]] || exit 2
[[ -s ident_done.txt ]] || { echo "ident stage not done"; exit 1; }
while read -r lo p; do for s in 1 2 3 4; do cpst "${p%%_*}" "${p}_p$s"; test -s "checkpoints/students/${p}_p${s}_76/params.pkl" || { echo "missing range student ${p}_p$s"; exit 1; }; done; done < needed.txt
[[ -s routes.txt ]] || python3 scripts/d127_route.py "$root" "$root/routed" > routes.txt || exit 1
mapfile -t MT < <(python3 scripts/d140_lib.py method "$NAME" $OFF $D20 sessions.json)
printf '%s\n' "${MT[@]}" > evals_method.txt
slot "${MT[@]}"
n=$(for x in "${MT[@]}"; do set -- $x; echo "eval/$6/$8/$3_$5_s$9/finished.txt"; done | xargs -r ls 2>/dev/null | wc -l)
((n == ${#MT[@]})) || { echo "missing method evaluations ($n of ${#MT[@]})"; exit 1; }
n=$(while read -r a k nm sp c cp lg u o; do echo "eval/$cp/$u/${nm}_${c}_s$o/finished.txt"; done < evals_fixed.txt | xargs -r ls 2>/dev/null | wc -l)
(( n == $(wc -l < evals_fixed.txt) )) || { echo "missing fixed evaluations ($n)"; exit 1; }
python3 - <<'EOF' > guard_cells.txt
import json
for cell, r in json.load(open("method_routes.json", encoding="utf-8")).items():
    if r["route"] == "guard":
        print(cell, r["cap"])
EOF
while read -r cell cap; do
    docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=$RP" -e D96_CONDS=$C -e "D127_UNITS=0 1" -v "$root:/run" -w /run/scripts simdist:latest \
        python d127_guard.py /run "$cell-d128_g_ens" $OFF /run "$cell-d95_k028_ens" /run "$cell-d122_t030_ens" "$cap" >> guard.txt 2>&1 || { echo "guard failed $cell"; exit 1; }
done < guard_cells.txt
python3 scripts/d140_check.py evals "$NAME" $OFF > check_evals.txt || { cat check_evals.txt; exit 1; }
dk python scripts/d140_cell.py "$NAME" $OFF > cell.txt 2>&1 || { echo "cell report failed"; tail -5 cell.txt; exit 1; }
log "test: $(tail -1 routes.txt); $(cat check_evals.txt)"
date -Iseconds > test_done.txt
