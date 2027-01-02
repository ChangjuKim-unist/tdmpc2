#!/usr/bin/env bash
# Design 147 (registered) orchestrator (gpu1 td/d147/run, after d147_setup.sh): scoreboard 1 on the design-140 test set (t1 t2 t3 t4 h3,
# 60 cells, the same session logs and test episodes as design 140). Stages:
#   0 reproduction check of the reused design-140 outputs: d142_alone_audit.sh on td/d140 (random.Random(147): 4 log jobs, 8 student
#     evaluations rerun alone into run/repro), tolerance D142_TOL = 1.0 (falls and seeds identical, per-episode return difference <= 1.0,
#     logs identical at array level);
#   1 W calibration walks (fcal_w, d144_lib.py calib W): letter 0 once in the first root (base 347000) and copied, letter n per condition
#     under its nuisance (base 347000 + 100 (i - 4): t1 347200 ... h3 347600);
#   2 rule E' stage (d141_cond_e.sh, D142_CONSEC=1 D142_J=2) per condition;
#   3 TW per condition: d144_tw.py trigger, W first-set logs (logs_w), W scoring (fcal_w -> scores_w.npz), W class and W offset logs,
#     re-stand check, d144_tw.py report (tw.json);
#   4 ET: d147_sb.py etplan, the evaluations ET needs, G composition, evaluation check, d147_sb.py cells (sb.json);
#   5 alone-rerun audit of this design's own two-per-GPU outputs (random.Random(147): 4 of its log jobs, up to 8 of its new evaluations),
#     same tolerance.
# Jobs run two per GPU (D54_PER_GPU=2, user decision 2026-12-29); a job left unfinished is retried once alone, after renaming slot folders
# with an Isaac PhysX GPU error to *.physxTS (never deleted). The report (d147_sb.py report, with D147_TW=1 only if design 146 passes)
# is run once after the design-146 verdict, outside this driver. Usage (in td/d147/run): bash scripts/d147_run.sh
# Design 148 options (unset = design 147): D147_DIR = design folder (default td/d147); D147_W0 = W calibration base of letter 0 (default
# 347000) and D147_WNBASE = base of letter n at condition index 0 (default D147_W0 - 400, i.e. 347000 + 100 (i - 4)); D147_REPRO = the
# compare.txt of an earlier reproduction check of the same design-140 outputs to reuse for stage 0. A condition without a nuisance
# (dev 0) walks its letter-n calibration under the nuisance of condition n, as design 140 did.
# Design 149 stage B options (unset = as before): D147_SEED_BASE (exported as D140_SEED_BASE, also into the containers), D147_OFF
# (evaluation offset, default 140000), D147_ARMS (fixed arms, default nominal broad oracle), D147_SKIP_REPRO (fresh sessions: no
# reproduction check), D147_REF (design folder whose evaluations count as not new in the audit sample, default td/d140).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9 || { echo "driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td; D=${D147_DIR:-$td/d147}
CONDS=${D147_CONDS:-t1 t2 t3 t4 h3}
OFF=${D147_OFF:-140000}  # design 149 stage B: 149000
export D54_LOCKDIR=$td/d107/run D54_PER_GPU=2 D140_OFF=$OFF D142_CONSEC=1 D142_J=2 SPEEDS="0.9 1.2" D140_ARMS=${D147_ARMS:-nominal broad oracle}
if [[ -n ${D147_SEED_BASE:-} ]]; then export D140_SEED_BASE=$D147_SEED_BASE; else unset D140_SEED_BASE; fi  # design 140: 140000
W0=${D147_W0:-347000}; WNB=${D147_WNBASE:-$((W0 - 400))}
PAT='fail to launch|Cuda context manager error'
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
dk() { docker run --rm --user "$(id -u):$(id -g)" -e D132_VOTE=3 -e D130_DROP06=/run/drop06.txt -e D136_ALL_ENS=1 -e "D140_SEED_BASE=${D140_SEED_BASE:-}" -e "D147_OFF=$OFF" -v "$PWD:/run" -w /run simdist:latest "$@"; }
cond() {
    read -r I C SET CALSRC NUI <<< "$(python3 scripts/d140_lib.py cond "$1")"; [[ $NUI == - ]] && NUI=; BW=$((WNB + 100 * I))
    NUIC=${NUI:-$(python3 scripts/d140_lib.py cond n | awk '{print $5}')}  # letter-n calibration nuisance (design 148: dev 0 uses n's)
}
fin() { local n=0 lr rs job; while read -r lr rs job; do [[ -n ${lr:-} ]] || continue; set -- $job; [[ -s $lr/$2/finished.txt ]] && n=$((n + 1)); done < "$1"; echo $n; }
runlines() {  # FILE NUI (in a condition root): "ROOT RS JOB..." log lines; pass 1 two per GPU, pass 2 one solo retry of unfinished jobs
    local f=$1 nui=$2 pass lr rs job s t
    for pass in pair solo; do
        local -a Q=()
        while read -r lr rs job; do
            [[ -n ${lr:-} ]] || continue
            set -- $job
            [[ -s $lr/$2/finished.txt ]] && continue
            if [[ $pass == solo ]]; then
                for s in "$lr/$2"/s0[0-9]; do
                    if [[ -d $s ]] && grep -qsE "$PAT" "$s/run.log"; then
                        t=$(date +%s); mv "$s" "$s.physxTS$t" && echo "$(date -Iseconds) $PWD: renamed $s -> $(basename "$s").physxTS$t (PhysX GPU error)" >> "$root/physx_retry.txt"
                    fi
                done
                echo "$(date -Iseconds) $PWD: solo retry $job" >> "$root/physx_retry.txt"
            fi
            Q+=("$lr|$rs|$job")
        done < "$f"
        ((${#Q[@]})) || return 0
        printf '%s\n' "${Q[@]}" | while IFS='|' read -r lr rs job; do
            e=(env); [[ $pass == solo ]] && e+=(-u D54_PER_GPU)
            e+=(LOGROOT="$lr" D134_NUI_N="$nui" D140_NUI="$nui"); [[ $rs == 1 ]] && e+=(D129_RESTAND=1)
            echo "${e[*]@Q} bash scripts/d54_slot_t.sh $job"
        done | xargs -r -d '\n' -P 8 -I{} bash -c '{} < /dev/null' > /dev/null 2>&1
    done
}
evrun() {  # FILE (in a condition root): d140_ev_job.sh lines; pass 1 two per GPU, pass 2 solo retry (PhysX evaluations renamed first)
    local f=$1 pass e t
    for pass in pair solo; do
        local -a Q=()
        while read -r line; do
            [[ -n $line ]] || continue
            set -- $line
            e=eval/$6/$8/$3_$5_s$9
            if [[ -d $e ]] && grep -qsE "$PAT" "$e"/run*.log; then
                t=$(date +%s); mv "$e" "$e.physxTS$t" && echo "$(date -Iseconds) $PWD: renamed $e -> $(basename "$e").physxTS$t (PhysX GPU error)" >> "$root/physx_retry.txt"
            fi
            [[ -s $e/finished.txt && -s $e/planner_eval.json ]] && continue
            [[ $pass == solo ]] && echo "$(date -Iseconds) $PWD: solo retry $line" >> "$root/physx_retry.txt"
            Q+=("$line")
        done < "$f"
        ((${#Q[@]})) || return 0
        if [[ $pass == pair ]]; then printf '%s\n' "${Q[@]}" | xargs -r -d '\n' -P 8 -I{} sh -c "bash scripts/d54_slot_t.sh {} < /dev/null" > /dev/null 2>&1
        else printf '%s\n' "${Q[@]}" | xargs -r -d '\n' -P 4 -I{} sh -c "env -u D54_PER_GPU bash scripts/d54_slot_t.sh {} < /dev/null" > /dev/null 2>&1; fi
    done
}
score_w() {  # in a condition root (BW set)
    dk sh -c "python scripts/d114_extract.py /run/fcal_w /run/scores_w.npz '/run/logs_w:*'" > extract_w.log 2>&1 || return 1
    grep -q "model F_V n A: \['vnom_n_$((BW + 1))'" extract_w.log || { echo "W F_V calibration of n not used"; return 1; }
    grep -q "model F_V 0 A: \['vnom_0_$((W0 + 1))'" extract_w.log || { echo "W F_V calibration of 0 not used"; return 1; }
}
log "d147 starting (repo $(cat repo_commit.txt), conditions $CONDS, two jobs per GPU)"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cmp -s image-id.txt "$td/d140/run/image-id.txt" || fail "simdist image differs from design 140"
# ---- stage 0: reproduction check of the reused design-140 outputs ----
if [[ -n ${D147_SKIP_REPRO:-} ]]; then  # design 149 stage B: fresh sessions, no reused design-140 outputs
    mkdir -p repro && echo "ALONE AUDIT not needed (fresh sessions, no reused design-140 outputs)" > repro/compare.txt
elif [[ -n ${D147_REPRO:-} ]]; then  # design 148
    grep -q "^ALONE AUDIT within tolerance\|^ALONE AUDIT identical" "$D147_REPRO" || fail "reused reproduction check did not pass"
    mkdir -p repro && cp "$D147_REPRO" repro/compare.txt
elif ! grep -q "^ALONE AUDIT within tolerance\|^ALONE AUDIT identical" repro/compare.txt 2> /dev/null; then
    D142_AUDIT_DIR=$root/repro D142_CMP_DIR=$root/scripts D142_TOL=1.0 bash scripts/d142_alone_audit.sh "$td/d140" 140000 4 8 147 > repro.out 2>&1 \
        || fail "reproduction check: $(tail -1 repro/compare.txt 2> /dev/null)"
fi
log "stage 0 reproduction check: $(tail -1 repro/compare.txt)"
# ---- stage 1: W calibration ----
first=${CONDS%% *}
for X in $CONDS; do
    (
        cd "$D/c_$X" || exit 1
        cond "$X"
        python3 scripts/d144_lib.py calib W n $BW > jobs_wcal_n.txt
        [[ $X == "$first" ]] && python3 scripts/d144_lib.py calib W 0 $W0 > jobs_wcal_0.txt && runlines jobs_wcal_0.txt ""
        runlines jobs_wcal_n.txt "$NUIC"
    ) &
done
wait
for X in $CONDS; do
    cd "$D/c_$X" || exit 1
    cond "$X"
    [[ $X == "$first" ]] || for d in "$D/c_$first"/fcal_w/v*_0_*; do [[ -s $d/finished.txt ]] && { [[ -e fcal_w/$(basename "$d") ]] || cp -r "$d" fcal_w/; }; done
    (($(ls -d fcal_w/v*_0_*/finished.txt 2> /dev/null | wc -l) == 12 && $(ls -d fcal_w/v*_n_*/finished.txt 2> /dev/null | wc -l) == 12)) || fail "c_$X W calibration walks"
    for t in fcal_w/v*_n_*/truth.txt; do grep -q " $NUIC " "$t" && grep -q "d143_ka_p1" "$t" || fail "c_$X W calibration truth $t"; done
    ! grep -lsE "$PAT" fcal_w/*/s0[0-9]/run.log > /dev/null || fail "c_$X PhysX error in a W calibration walk"
done
cd "$root" || exit 1
log "stage 1 W calibration done (12 clean walks + 12 per condition)"
# ---- stage 2: rule E' ----
(nohup bash "$root/scripts/d142_physx_retry2.sh" "$D" "$OFF" >> physx_retry.out 2>&1 < /dev/null &)
for X in $CONDS; do
    [[ -s $D/c_$X/e_done.txt ]] || (bash "$D/c_$X/scripts/d141_cond_e.sh" "$X" >> "$D/c_$X/e.log" 2>&1; echo "$(date -Iseconds) $X rule-E' exit $?" >> conds.log) &
done
wait
bad=""; for X in $CONDS; do [[ -s $D/c_$X/e_done.txt ]] || bad="$bad $X"; done
[[ -z $bad ]] || fail "rule-E' stage:$bad"
log "stage 2 rule E' done"
# ---- stage 3: TW ----
for X in $CONDS; do
    (
        cd "$D/c_$X" || exit 1
        cond "$X"
        [[ -s tw.json ]] && exit 0
        mkdir -p logs_w
        dk python scripts/d144_tw.py trigger "$X" > jobs_w1.txt 2> trigger.err || { echo "c_$X trigger" > tw_fail.txt; exit 1; }
        runlines jobs_w1.txt "$NUI"
        (($(fin jobs_w1.txt) == $(grep -c '' jobs_w1.txt))) || { echo "c_$X W first-set logs" > tw_fail.txt; exit 1; }
        if [[ -s jobs_w1.txt ]]; then
            score_w > score_w.txt 2>&1 || { echo "c_$X W scoring: $(cat score_w.txt)" > tw_fail.txt; exit 1; }
            dk python scripts/d144_tw.py woffs "$X" > jobs_w2.txt 2> woffs.err || { echo "c_$X W class" > tw_fail.txt; exit 1; }
            runlines jobs_w2.txt "$NUI"
            (($(fin jobs_w2.txt) == $(grep -c '' jobs_w2.txt))) || { echo "c_$X W offset logs" > tw_fail.txt; exit 1; }
            [[ -s jobs_w2.txt ]] && { score_w > score_w.txt 2>&1 || { echo "c_$X W scoring (offsets): $(cat score_w.txt)" > tw_fail.txt; exit 1; }; }
            dk python scripts/d129_restand_check.py 'logs_w/*' > restand_w.txt 2>&1
            grep -q '^R ok' restand_w.txt || grep -q '^R FAIL (0 of 0 later' restand_w.txt || { echo "c_$X W re-stand" > tw_fail.txt; exit 1; }
        else
            echo '{}' > wclass.json; : > jobs_w2.txt
        fi
        dk python scripts/d144_tw.py report "$X" > report_tw.txt 2>&1 || { echo "c_$X TW report: $(head -3 report_tw.txt)" > tw_fail.txt; exit 1; }
    ) &
done
wait
bad=""; for X in $CONDS; do [[ -s $D/c_$X/tw.json ]] || bad="$bad $X ($(cat "$D/c_$X/tw_fail.txt" 2> /dev/null))"; done
[[ -z $bad ]] || fail "TW stage:$bad"
log "stage 3 TW done: $(for X in $CONDS; do echo -n "$X $(head -1 "$D/c_$X/report_tw.txt" | cut -c1-40); "; done)"
# ---- stage 4: ET ----
for X in $CONDS; do
    cd "$D/c_$X" || exit 1
    cond "$X"
    export D140_NUI="$NUI" D134_NUI_N="$NUI"  # design 148 fix: evaluation jobs of letter n need the nuisance (d140_ev_job.sh); d147 ran none
    dk python scripts/d147_sb.py etplan "$X" > et.txt 2>&1 || fail "c_$X ET plan: $(tail -3 et.txt)"
    evrun evals_et.txt
    while read -r line; do [[ -n $line ]] && { set -- $line; [[ -s eval/$6/$8/$3_$5_s$9/finished.txt ]] || fail "c_$X ET evaluation $3 unit $8"; }; done < evals_et.txt
    dk python scripts/d147_sb.py guards "$X" > guard_cells_et.txt || fail "c_$X guards"
    while read -r cell cap; do
        docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=0.721348" -e D96_CONDS=$C -e "D127_UNITS=0 1" -v "$PWD:/run" -w /run/scripts simdist:latest \
            python d127_guard.py /run "$cell-d128_g_ens" "$OFF" /run "$cell-d95_k028_ens" /run "$cell-d122_t030_ens" "$cap" >> guard_et.txt 2>&1 || fail "c_$X guard $cell"
    done < guard_cells_et.txt
    python3 scripts/d140_check.py evals "$X" "$OFF" > check_evals_et.txt || fail "c_$X evaluation check: $(tail -3 check_evals_et.txt)"
    dk python scripts/d147_sb.py cells "$X" > sb.txt 2>&1 || fail "c_$X cells: $(tail -3 sb.txt)"
done
cd "$root" || exit 1
log "stage 4 ET done ($(cat "$D"/c_*/evals_et.txt | grep -c .) ET evaluation lines)"
# ---- stage 5: alone-rerun audit of this design's own two-per-GPU outputs ----
A=$root/alone_audit; mkdir -p "$A"
python3 - "$D" "$CONDS" "${D147_REF:-$td/d140}" > "$A/sample.txt" <<'EOF' || fail "audit sampling"
import os, random, sys
D, conds, ref = sys.argv[1], sys.argv[2].split(), sys.argv[3]
logs, evs = [], []
for c in conds:
    r = f"{D}/c_{c}"
    for f in ("jobs_wcal_0.txt", "jobs_wcal_n.txt", "jobs_w1.txt", "jobs_w2.txt"):
        for l in open(f"{r}/{f}") if os.path.exists(f"{r}/{f}") else []:
            w = l.split()
            if len(w) > 3 and os.path.isfile(f"{r}/{w[0]}/{w[3]}/finished.txt"):
                logs.append((c, l.strip()))
    for f in ("evals_early.txt", "evals_et.txt"):
        for l in open(f"{r}/{f}") if os.path.exists(f"{r}/{f}") else []:
            w = l.split()
            e = "eval/%s/%s/%s_%s_s%s" % (w[5], w[7], w[2], w[4], w[8])
            if os.path.isfile(f"{r}/{e}/planner_eval.json") and not os.path.exists(f"{ref}/c_{c}/{e}"):
                evs.append((c, l.strip()))
logs, evs = sorted(set(logs)), sorted(set(evs))
rng = random.Random(147)
for c, l in rng.sample(logs, min(4, len(logs))):
    print("log", c, l)
for c, l in rng.sample(evs, min(8, len(evs))):
    print("eval", c, l)
print(f"# drawn with random.Random(147) from {len(logs)} log jobs and {len(evs)} new evaluations of this design")
EOF
args=()
while read -r kind X rest; do
    [[ $kind == \#* ]] && continue
    r=$A/c_$X
    if [[ ! -d $r/scripts ]]; then mkdir -p "$r/eval"; cp -r "$D/c_$X/scripts" "$r/"; mkdir -p "$r/checkpoints"; cp -rl "$D/c_$X/checkpoints/students" "$r/checkpoints/"; fi
    (cd "$D/c_$X" && cond "$X" && echo "$NUI") > "$A/nui_$X.txt"
    nui=$(cat "$A/nui_$X.txt")
    if [[ $kind == log ]]; then
        read -r lr rs job <<< "$rest"; set -- $job
        (cd "$r" && mkdir -p "$lr" && [[ -s $lr/$2/finished.txt ]] || { e=(env -u D54_PER_GPU LOGROOT="$lr" D134_NUI_N="$nui" D140_NUI="$nui"); [[ $rs == 1 ]] && e+=(D129_RESTAND=1); "${e[@]}" bash scripts/d54_slot_t.sh $job < /dev/null > /dev/null 2>&1; }) &
        args+=(log "/d/c_$X/$lr/$2" "/a/c_$X/$lr/$2")
    else
        set -- $rest
        (cd "$r" && [[ -s eval/$6/$8/$3_$5_s$9/finished.txt ]] || env -u D54_PER_GPU D134_NUI_N="$nui" D140_NUI="$nui" bash scripts/d54_slot_t.sh $rest < /dev/null > /dev/null 2>&1) &
        args+=(eval "/d/c_$X/eval/$6/$8/$3_$5_s$9" "/a/c_$X/eval/$6/$8/$3_$5_s$9")
    fi
done < "$A/sample.txt"
wait
docker run --rm -e D142_TOL=1.0 -e "D142_RET_ONLY=${D142_RET_ONLY:-}" -v "$D:/d:ro" -v "$A:/a:ro" -v "$root/scripts:/s:ro" simdist:latest python /s/d142_alone_cmp.py "${args[@]}" > "$A/compare.txt" 2>&1 \
    || fail "alone audit: $(tail -1 "$A/compare.txt")"
log "stage 5 alone audit: $(tail -1 "$A/compare.txt")"
{
    echo "PHYSX log slot runs with the error (W calibration and W logs): $(ls "$D"/c_*/{fcal_w,logs_w}/*/s0[0-9]*/run.log 2> /dev/null | xargs -r grep -lE "$PAT" | wc -l) of $(ls -d "$D"/c_*/{fcal_w,logs_w}/*/s0[0-9]* 2> /dev/null | wc -l)"
    echo "PHYSX renamed outputs $(grep -c -- '->' physx_retry.txt 2> /dev/null || echo 0), solo retries $(grep -c 'solo retry' physx_retry.txt 2> /dev/null || echo 0), loop resubmissions $(grep -c resubmitted physx_retry.txt 2> /dev/null || echo 0)"
} > physx.txt
date -Iseconds > ready.txt
log "ready for the report (after the design-146 verdict): $(tr '\n' ' ' < physx.txt)"
