#!/usr/bin/env bash
# Design 145 (registered; local RTX 3060, gpu1 and gpu4 off-limits): the design-144 comparison (frozen identification F, R only, vs
# two-walker identification TW) on test conditions with fresh seeds (D140_SEED_BASE = 260000). Conditions D145_CONDS (default "t4 t1"),
# one root RUN/c_NAME each (d144_local_setup.sh with D144_ROOTS). Per condition, in order:
#   calibration: the clean (letter 0) walks of both walkers are copied from design 144 (D144 = its c_0; the clean condition is the same);
#     the letter-n walks are walked under the condition's nuisance (D134_NUI_N): R fcal + calib + lcal (23, seed base
#     BR = 290000 + 1000 (i - 5), i = condition index) and, if a session switched, W fcal (12, base BR + 500);
#   first set (d140_lib phase1), scoring, identification, leg decisions, switch logs (d144_tw.py trigger);
#   W path (W first-set logs, W scoring, W class, W offset logs, W scoring);
#   frozen second set and offset walk, scoring, identification, leg decisions again, harness checks, d144_tw.py report.
# Then d144_tw.py verdict over the conditions (D144_CONDS) -> verdict.txt. One simulator job at a time (d54_slot_local.sh).
# Design 146: D145_CONDS="t2 t3 h3" and D145_TITLE (verdict title; default the design-145 title).
# Usage (in RUN): bash c_t4/scripts/d145_local_run.sh   (design 146: D145_CONDS="t2 t3 h3" ... bash c_t2/scripts/d145_local_run.sh)
set -uo pipefail
RUN=$(pwd)
exec 9>"$RUN/driver.lock"; flock -n 9 || { echo "driver already running"; exit 1; }
CONDS=${D145_CONDS:-t4 t1}
D144=${D144:-/home/rml/td_local/d144/run/c_0}
export D140_SEED_BASE=260000 SPEEDS="0.9 1.2" D54_LOCAL_WAIT_MIB=1500
R=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
WM=d143_ka_p1,d143_ka_p2,d143_ka_p3,d143_ka_p4
CLASS="0.997 1.05 1000000000" VOTE=3 READ=lb0.002 LEGSET="50 0.85 1.02" TI=10
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
runjobs() {  # FILE of "ROOT RESTAND JOB..." lines, run one at a time in the current condition root
    local line root rs job
    local -a JL
    mapfile -t JL < "$1"
    for line in "${JL[@]}"; do
        read -r root rs job <<< "$line"
        [[ -n ${root:-} ]] || continue
        set -- $job
        [[ -s $root/$2/finished.txt ]] && continue
        if [[ $rs == 1 ]]; then env LOGROOT="$root" D129_RESTAND=1 bash scripts/d54_slot_local.sh $job < /dev/null
        else env LOGROOT="$root" bash scripts/d54_slot_local.sh $job < /dev/null; fi
    done
}
finished() {
    local n=0 line root rs job
    while read -r root rs job; do [[ -n ${root:-} ]] || continue; set -- $job; [[ -s $root/$2/finished.txt ]] && n=$((n + 1)); done < "$1"
    echo $n
}
dk() { docker run --rm -e D130_DROP06=/run/drop06.txt -e D140_SEED_BASE=260000 -e D132_VOTE=$VOTE -e D136_ALL_ENS=1 -v "$PWD:/run" -w /run simdist:latest "$@"; }
score_r() {  # $1 = R calibration base of letter n
    dk sh -c "python scripts/d114_extract.py /run/fcal /run/scores.npz '/run/logs:*' && python scripts/d112_extract.py /run/calib /run/lcal /run/L.npz '/run/logs:*'" > extract.log 2>&1 || return 1
    grep -q "model F_V n A: \['vnom_n_$(($1 + 1))'" extract.log || { echo "F_V calibration of n not used"; return 1; }
    [[ $(grep -c "model n: .. calibration logs \['lcal.._n_$(($1 / 100))" extract.log) == 4 ]] || { echo "leg calibration of n not used"; return 1; }
    grep -q "model F_V 0 A: \['vnom_0_144001'" extract.log || { echo "clean F_V calibration not used"; return 1; }
}
score_w() {  # $1 = W calibration base of letter n
    dk sh -c "python scripts/d114_extract.py /run/fcal_w /run/scores_w.npz '/run/logs_w:*'" > extract_w.log 2>&1 || return 1
    grep -q "model F_V n A: \['vnom_n_$(($1 + 1))'" extract_w.log || { echo "W F_V calibration of n not used"; return 1; }
}
ident() {
    : > identification.txt
    while read -r cell true bn b0 nn n0 ipre opre; do
        docker run --rm -e D140_LAZY=1 -e "D102_CLASS=$CLASS" -e D130_DROP06=/run/drop06.txt -e D132_VOTE=$VOTE -v "$PWD:/run" -w /run simdist:latest \
            python scripts/d117_identify.py scores.npz "identification_$cell.json" "$true" "$bn" "$b0" "$nn" "$n0" 6 $TI 6 $TI 0.36 "$ipre" "$opre" $READ >> identification.txt 2>&1 || return 1
    done < <(python3 scripts/d140_lib.py idargs "$1")
    [[ $(ls identification_*.json | wc -l) == 12 ]]
}
integ() {
    docker run --rm -e "D108_SETTING=$CLASS $TI" -e D132_VOTE=$VOTE -e D130_CONFIRM_S03=1 -e "D134_LEG_SET=$LEGSET" -e D130_DROP06=/run/drop06.txt \
        -e "D134_SESSIONS_OUT=/run/sessions_$1.json" -v "$PWD:/run" -w /run simdist:latest \
        sh -c "python scripts/d134_integrate.py /run/scores.npz /run/L.npz $(ls identification_*.json | sed 's|^|/run/|' | tr '\n' ' ')" > "integ_$1.txt" 2>&1 < /dev/null
}
copyclean() {  # SRCDIR DSTDIR PATTERN: the clean (letter 0) calibration walks of design 144
    local d; mkdir -p "$2"
    for d in "$1"/$3; do [[ -s $d/finished.txt ]] || fail "clean calibration $d not finished"; [[ -e $2/$(basename "$d") ]] || cp -r "$d" "$2/"; done
}
log "d145 local starting (repo $(cat "$RUN/c_${CONDS%% *}/repo_commit.txt")), conditions $CONDS"
for X in $CONDS; do
    cd "$RUN/c_$X" || exit 1
    read -r I C SET CALSRC NUI <<< "$(python3 scripts/d140_lib.py cond "$X")"
    [[ $C == n && $SET == test && $NUI != - ]] || fail "c_$X is not a test condition with a nuisance"
    export D134_NUI_N=$NUI
    BR=$((290000 + 1000 * (I - 5))); BW=$((BR + 500))
    mkdir -p logs logs_w fcal calib lcal fcal_w; [[ -e drop06.txt ]] || : > drop06.txt
    # ---- calibration ----
    copyclean "$D144/fcal" fcal 'v*_0_*'; copyclean "$D144/calib" calib '*_0_*'; copyclean "$D144/lcal" lcal 'lcal*_0_*'; copyclean "$D144/fcal_w" fcal_w 'v*_0_*'
    (($(ls -d fcal/v*_0_* | wc -l) == 12 && $(ls -d calib/*_0_* | wc -l) == 3 && $(ls -d lcal/lcal*_0_* | wc -l) == 8 && $(ls -d fcal_w/v*_0_* | wc -l) == 12)) || fail "c_$X clean calibration copies"
    python3 scripts/d144_lib.py calib R n $BR > jobs_cal_r.txt
    runjobs jobs_cal_r.txt
    (($(finished jobs_cal_r.txt) == 23)) || fail "c_$X R calibration walks ($(finished jobs_cal_r.txt) of 23)"
    for f in fcal/v*_n_*/truth.txt calib/*_n_*/truth.txt lcal/lcal*_n_*/truth.txt; do grep -q " $NUI " "$f" || fail "c_$X calibration nuisance $f"; done
    for f in lcal/lcal*_n_*/truth.txt; do grep -q " restand\$" "$f" || fail "c_$X calibration restand $f"; done
    log "c_$X finished R calibration (23 walks, nuisance $NUI)"
    # ---- first set, phase-1 identification, switch logs ----
    python3 scripts/d140_lib.py phase1 "$X" $R | sed 's/^/logs 1 /' > jobs_phase1.txt
    runjobs jobs_phase1.txt
    (($(finished jobs_phase1.txt) == 72)) || fail "c_$X first-set logs ($(finished jobs_phase1.txt) of 72)"
    score_r $BR || fail "c_$X scoring (phase 1)"
    ident "$X" || fail "c_$X identification (phase 1)"
    integ 1 || fail "c_$X integrate (phase 1)"
    cp sessions_1.json sessions1.json || exit 1
    dk python scripts/d144_tw.py trigger "$X" > jobs_w1.txt 2> trigger.err || fail "c_$X trigger"
    log "c_$X phase 1 done; $(grep '^SESSIONS' integ_1.txt); switched sessions $(python3 -c "import json;print(sum(1 for v in json.load(open('trigger.json')).values() if v['k']))")"
    # ---- W path ----
    if [[ -s jobs_w1.txt ]]; then
        python3 scripts/d144_lib.py calib W n $BW > jobs_cal_w.txt
        runjobs jobs_cal_w.txt
        (($(finished jobs_cal_w.txt) == 12)) || fail "c_$X W calibration walks ($(finished jobs_cal_w.txt) of 12)"
        for f in fcal_w/v*_n_*/truth.txt; do grep -q " $NUI " "$f" && grep -q " $WM/" "$f" || fail "c_$X W calibration $f"; done
        runjobs jobs_w1.txt
        (($(finished jobs_w1.txt) == $(grep -c '' jobs_w1.txt))) || fail "c_$X W first-set logs"
        score_w $BW || fail "c_$X W scoring (first set)"
        dk python scripts/d144_tw.py woffs "$X" > jobs_w2.txt 2> woffs.err || fail "c_$X W class"
        if [[ -s jobs_w2.txt ]]; then
            runjobs jobs_w2.txt
            (($(finished jobs_w2.txt) == $(grep -c '' jobs_w2.txt))) || fail "c_$X W offset logs"
            score_w $BW || fail "c_$X W scoring (offsets)"
        fi
        log "c_$X W path done: W class $(tr -d '\n ' < wclass.json)"
    else
        echo '{}' > wclass.json
        log "c_$X no session switched; W path skipped"
    fi
    # ---- frozen phase 2, final identification, checks, report ----
    python3 scripts/d140_lib.py phase2 "$X" $R sessions1.json | sed 's/^/logs 1 /' > jobs_phase2.txt
    runjobs jobs_phase2.txt
    (($(finished jobs_phase2.txt) == $(grep -c '' jobs_phase2.txt))) || fail "c_$X phase-2 logs"
    score_r $BR || fail "c_$X scoring (final)"
    ident "$X" || fail "c_$X identification (final)"
    integ 2 || fail "c_$X integrate (final)"
    cp sessions_2.json sessions.json || exit 1
    cmp -s sessions1.json sessions.json || fail "c_$X leg decisions changed between passes"
    python3 scripts/d140_check.py logs "$X" > check_logs.txt || fail "c_$X log check: $(tail -3 check_logs.txt)"
    docker run --rm -e D107_PARTIAL=1 -v "$PWD:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || fail "c_$X seed audit"
    python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || fail "c_$X seed check: $(tail -1 seedcheck.txt)"
    dk python scripts/d129_restand_check.py 'logs/*' > restand.txt 2>&1 || fail "c_$X restand check"
    grep -q '^R ok' restand.txt || fail "c_$X re-stand (R)"
    if ls logs_w/*/finished.txt > /dev/null 2>&1; then
        dk python scripts/d129_restand_check.py 'logs_w/*' > restand_w.txt 2>&1 || fail "c_$X restand check (W)"
        # execution record 2027-01-01: W logs without any later reset (W never fell) give "R FAIL (0 of 0 ...)"; nothing to check then
        grep -q '^R ok' restand_w.txt || grep -q '^R FAIL (0 of 0 later' restand_w.txt || fail "c_$X re-stand (W)"
    fi
    dk python scripts/d144_tw.py report "$X" > report.txt 2>&1 || fail "c_$X report: $(tail -3 report.txt)"
    log "c_$X final: $(grep '^SESSIONS' integ_2.txt); $(head -1 check_logs.txt); $(tail -1 seedcheck.txt); $(head -1 report.txt)"
done
cd "$RUN" || exit 1
first=${CONDS%% *}
docker run --rm -e "D144_CONDS=$CONDS" -e "D144_TITLE=${D145_TITLE:-# 설계 145 · 두 걷기 정책 식별, 시험 교란 ($CONDS), 새 시드, 로컬}" -v "$RUN:/r" -w "/r/c_$first" simdist:latest \
    python scripts/d144_tw.py verdict /r > verdict_report.txt 2>&1 || fail "verdict"
grep '^VERDICT' verdict_report.txt > verdict.txt
log "finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
