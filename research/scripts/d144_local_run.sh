#!/usr/bin/env bash
# Design 144 (registered; local RTX 3060, gpu1 and gpu4 off-limits): two-walker identification (R = d95_k028 first; W = d143_ka after
# an ALL vote in R's logs 1-3) against the frozen design-140 identification (R only), dev conditions 0 and n, one session per fault
# cell, seed base 250000. RUN/c_0 and RUN/c_n are design-140-form condition roots built by d144_local_setup.sh. Steps:
#   1. R calibration walks of both letters (d144_lib.py calib R 0|n: fcal, calib, lcal; walked in c_0, copied into c_n);
#   2. per condition: first set (d140_lib phase1, re-stand), scoring (F_V d114_extract, model L d112_extract), identification
#      (d117_identify, lazy), leg decisions (d134_integrate), switch logs (d144_tw.py trigger);
#   3. if any session switched: W calibration walks (fcal_w), per condition the W first-set logs, W scoring (d114_extract on fcal_w),
#      W class (d144_tw.py woffs), the W offset logs, W scoring again;
#   4. per condition: the frozen second set and offset walk (d140_lib phase2), scoring, identification, leg decisions again (must not
#      change), harness checks (d140_check logs, seed audit, re-stand check on logs and logs_w), d144_tw.py report;
#   5. d144_tw.py verdict over both conditions -> verdict.txt.
# One simulator job at a time (d54_slot_local.sh: 25 min per 10-s log, 45 min per 70-s calibration walk, one retry; waits for GPU
# memory <= 1500 MiB). Usage (in RUN): bash c_0/scripts/d144_local_run.sh
set -uo pipefail
RUN=$(pwd)
exec 9>"$RUN/driver.lock"; flock -n 9 || { echo "driver already running"; exit 1; }
export D140_SEED_BASE=250000 SPEEDS="0.9 1.2" D54_LOCAL_WAIT_MIB=1500
R=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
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
finished() {  # FILE -> number of its jobs with finished.txt
    local n=0 line root rs job
    while read -r root rs job; do [[ -n ${root:-} ]] || continue; set -- $job; [[ -s $root/$2/finished.txt ]] && n=$((n + 1)); done < "$1"
    echo $n
}
dk() { docker run --rm -e D130_DROP06=/run/drop06.txt -e D140_SEED_BASE=250000 -e D132_VOTE=$VOTE -e D136_ALL_ENS=1 -v "$PWD:/run" -w /run simdist:latest "$@"; }
letter() { [[ $1 == 0 ]] && echo 0 || echo n; }
score_r() {  # $1 = condition letter
    local b; b=$([[ $1 == 0 ]] && echo 144000 || echo 144100)
    dk sh -c "python scripts/d114_extract.py /run/fcal /run/scores.npz '/run/logs:*' && python scripts/d112_extract.py /run/calib /run/lcal /run/L.npz '/run/logs:*'" > extract.log 2>&1 || return 1
    grep -q "model F_V $1 A: \['vnom_$1_$((b + 1))'" extract.log || { echo "F_V calibration of $1 not used"; return 1; }
    [[ $(grep -c "model $1: .. calibration logs \['lcal.._$1_$((b / 100))" extract.log) == 4 ]] || { echo "leg calibration of $1 not used"; return 1; }
}
score_w() {
    local b; b=$([[ $1 == 0 ]] && echo 144200 || echo 144300)
    dk sh -c "python scripts/d114_extract.py /run/fcal_w /run/scores_w.npz '/run/logs_w:*'" > extract_w.log 2>&1 || return 1
    grep -q "model F_V $1 A: \['vnom_$1_$((b + 1))'" extract_w.log || { echo "W F_V calibration of $1 not used"; return 1; }
}
ident() {  # $1 = NAME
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
copycal() {  # calibration walks walked in c_0 -> c_n
    local s d
    for s in "$@"; do mkdir -p "$RUN/c_n/$s"; for d in "$RUN/c_0/$s"/*; do [[ -e $RUN/c_n/$s/$(basename "$d") ]] || cp -r "$d" "$RUN/c_n/$s/"; done; done
}
log "d144 local starting (repo $(cat "$RUN/c_0/repo_commit.txt"))"
# ---- 1. R calibration walks ----
cd "$RUN/c_0" || exit 1
mkdir -p logs fcal calib lcal fcal_w logs_w; [[ -e drop06.txt ]] || : > drop06.txt
{ python3 scripts/d144_lib.py calib R 0; python3 scripts/d144_lib.py calib R n; } > "$RUN/jobs_cal_r.txt"
runjobs "$RUN/jobs_cal_r.txt"
(($(finished "$RUN/jobs_cal_r.txt") == 46)) || fail "R calibration walks ($(finished "$RUN/jobs_cal_r.txt") of 46)"
for f in fcal/v*_n_*/truth.txt calib/*_n_*/truth.txt lcal/lcal*_n_*/truth.txt; do grep -q " friction=0.5,add_mass=1.5,delay=1 " "$f" || fail "calibration nuisance $f"; done
for f in fcal/v*_0_*/truth.txt calib/*_0_*/truth.txt lcal/lcal*_0_*/truth.txt; do grep -q " none " "$f" || fail "calibration nuisance $f"; done
for f in lcal/*/truth.txt; do grep -q " restand\$" "$f" || fail "calibration restand $f"; done
copycal fcal calib lcal
log "finished R calibration (46 walks)"
# ---- 2. first set, phase-1 identification, switch logs ----
for X in 0 n; do
    cd "$RUN/c_$X" || exit 1
    mkdir -p logs logs_w fcal_w; [[ -e drop06.txt ]] || : > drop06.txt
    python3 scripts/d140_lib.py phase1 "$X" $R | sed 's/^/logs 1 /' > jobs_phase1.txt
    runjobs jobs_phase1.txt
    (($(finished jobs_phase1.txt) == 72)) || fail "c_$X first-set logs ($(finished jobs_phase1.txt) of 72)"
    score_r "$X" || fail "c_$X scoring (phase 1)"
    ident "$X" || fail "c_$X identification (phase 1)"
    integ 1 || fail "c_$X integrate (phase 1)"
    cp sessions_1.json sessions1.json || exit 1
    dk python scripts/d144_tw.py trigger "$X" > jobs_w1.txt 2> trigger.err || fail "c_$X trigger"
    log "c_$X phase 1 done; $(grep '^SESSIONS' integ_1.txt); switched sessions $(python3 -c "import json;print(sum(1 for v in json.load(open('trigger.json')).values() if v['k']))")"
done
# ---- 3. W path ----
if [[ -s $RUN/c_0/jobs_w1.txt || -s $RUN/c_n/jobs_w1.txt ]]; then
    cd "$RUN/c_0" || exit 1
    { python3 scripts/d144_lib.py calib W 0; python3 scripts/d144_lib.py calib W n; } > "$RUN/jobs_cal_w.txt"
    runjobs "$RUN/jobs_cal_w.txt"
    (($(finished "$RUN/jobs_cal_w.txt") == 24)) || fail "W calibration walks ($(finished "$RUN/jobs_cal_w.txt") of 24)"
    for f in fcal_w/*/truth.txt; do grep -q " d143_ka_p1,d143_ka_p2,d143_ka_p3,d143_ka_p4/" "$f" || fail "W calibration walker $f"; done
    copycal fcal_w
    log "finished W calibration (24 walks)"
    for X in 0 n; do
        cd "$RUN/c_$X" || exit 1
        [[ -s jobs_w1.txt ]] || { echo '{}' > wclass.json; continue; }
        runjobs jobs_w1.txt
        (($(finished jobs_w1.txt) == $(grep -c '' jobs_w1.txt))) || fail "c_$X W first-set logs"
        score_w "$X" || fail "c_$X W scoring (first set)"
        dk python scripts/d144_tw.py woffs "$X" > jobs_w2.txt 2> woffs.err || fail "c_$X W class"
        if [[ -s jobs_w2.txt ]]; then
            runjobs jobs_w2.txt
            (($(finished jobs_w2.txt) == $(grep -c '' jobs_w2.txt))) || fail "c_$X W offset logs"
            score_w "$X" || fail "c_$X W scoring (offsets)"
        fi
        log "c_$X W path done: W class $(tr -d '\n ' < wclass.json)"
    done
else
    for X in 0 n; do echo '{}' > "$RUN/c_$X/wclass.json"; done
    log "no session switched; W path skipped"
fi
# ---- 4. frozen phase 2, final identification, checks, report ----
for X in 0 n; do
    cd "$RUN/c_$X" || exit 1
    python3 scripts/d140_lib.py phase2 "$X" $R sessions1.json | sed 's/^/logs 1 /' > jobs_phase2.txt
    runjobs jobs_phase2.txt
    (($(finished jobs_phase2.txt) == $(grep -c '' jobs_phase2.txt))) || fail "c_$X phase-2 logs"
    score_r "$X" || fail "c_$X scoring (final)"
    ident "$X" || fail "c_$X identification (final)"
    integ 2 || fail "c_$X integrate (final)"
    cp sessions_2.json sessions.json || exit 1
    cmp -s sessions1.json sessions.json || fail "c_$X leg decisions changed between passes"
    python3 scripts/d140_check.py logs "$X" > check_logs.txt || fail "c_$X log check: $(tail -3 check_logs.txt)"
    docker run --rm -e D107_PARTIAL=1 -v "$PWD:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || fail "c_$X seed audit"
    python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || fail "c_$X seed check: $(tail -1 seedcheck.txt)"
    dk python scripts/d129_restand_check.py 'logs/*' > restand.txt 2>&1 || fail "c_$X restand check"
    grep -q '^R ok' restand.txt || fail "c_$X re-stand (R)"
    if [[ -d logs_w ]] && ls logs_w/*/finished.txt > /dev/null 2>&1; then
        dk python scripts/d129_restand_check.py 'logs_w/*' > restand_w.txt 2>&1 || fail "c_$X restand check (W)"
        grep -q '^R ok' restand_w.txt || fail "c_$X re-stand (W)"
    fi
    dk python scripts/d144_tw.py report "$X" > report.txt 2>&1 || fail "c_$X report: $(tail -3 report.txt)"
    log "c_$X final: $(grep '^SESSIONS' integ_2.txt); $(head -1 check_logs.txt); $(tail -1 seedcheck.txt); $(head -1 report.txt)"
done
# ---- 5. verdict ----
cd "$RUN" || exit 1
docker run --rm -v "$RUN:/r" -w /r/c_0 simdist:latest python scripts/d144_tw.py verdict /r > verdict_report.txt 2>&1 || fail "verdict"
grep '^VERDICT' verdict_report.txt > verdict.txt
log "finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
