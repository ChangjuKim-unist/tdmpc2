#!/usr/bin/env bash
# Design 149 (registered) stage A orchestrator (gpu1 td/d149/a/run, after d149_setup_a.sh): the gated in-log switch G on the design-140
# dev sessions (conditions 0 n h1 h2 d1 d2; roots td/d149/a/c_X = hard-link copies of td/d148/c_X, new outputs under new names only).
# Per condition: d149_gs.py alltrig (ALL line, switch log j, W first-set logs TW did not walk -> logs_w1), W scoring with the design-148 W
# calibration (fcal_w -> scores_w1.npz), d149_gs.py woffs (W class, W offsets TW did not walk), scoring again, re-stand check; then
# d149_gs.py plan, the evaluations G needs (offset 140000), G composites (d127_guard), evaluation check, d149_gs.py cells (checks, gs.json);
# alone-rerun audit of this stage's own two-per-GPU outputs (random.Random(149): up to 4 log jobs, up to 8 new evaluations; tolerance 1.0:
# falls and seeds identical, per-episode return difference <= 1.0, logs identical at array level); d149_gs.py stagea -> report_a.txt.
# Jobs run two per GPU (D54_PER_GPU=2, user decision 2026-12-29); a job left unfinished is retried once alone after renaming slot folders
# with an Isaac PhysX GPU error to *.physxTS (never deleted). Usage (in td/d149/a/run): bash scripts/d149_stage_a.sh
# Stage B options (unset = stage A): D149_SEED_BASE (exported as D140_SEED_BASE, also into the containers), D149_OFF (evaluation offset,
# default 140000), D149_W0 / D149_WNB (W calibration bases, default 348000 / 348100), D149_REF (design folder whose evaluations count as
# not new in the audit sample, default td/d148), D149_TAG (suffix of the audit folder, lock, physx and finished files), D149_MODE (report
# mode of d149_gs.py, default stagea; stageb writes report_b.txt), D149_TW (passed to the report), D149_TW_FILE (the report waits until
# this file holds 0 or 1 and uses it as D149_TW).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
TAG=${D149_TAG:-}; MODE=${D149_MODE:-stagea}
exec 9>"driver$TAG.lock"; flock -n 9 || { echo "driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td; D=${D149_A:-$td/d149/a}
CONDS=${D149_CONDS:-0 n h1 h2 d1 d2}
export D54_LOCKDIR=$td/d107/run D54_PER_GPU=2 SPEEDS="0.9 1.2"
if [[ -n ${D149_SEED_BASE:-} ]]; then export D140_SEED_BASE=$D149_SEED_BASE; else unset D140_SEED_BASE; fi  # stage A: 140000
OFF=${D149_OFF:-140000}; REF=${D149_REF:-$td/d148}
W0=${D149_W0:-348000}; WNB=${D149_WNB:-348100}  # W calibration bases (stage A: design 148's)
PAT='fail to launch|Cuda context manager error'
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
dk() { docker run --rm --user "$(id -u):$(id -g)" -e D132_VOTE=3 -e D130_DROP06=/run/drop06.txt -e D136_ALL_ENS=1 -e "D140_SEED_BASE=${D140_SEED_BASE:-}" -e "D149_OFF=$OFF" -v "$PWD:/run" -w /run simdist:latest "$@"; }
cond() { read -r I C SET CALSRC NUI <<< "$(python3 scripts/d140_lib.py cond "$1")"; [[ $NUI == - ]] && NUI=; BW=$((WNB + 100 * I)); }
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
            mkdir -p "$lr"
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
score_w1() {  # in a condition root (BW set): the logs_w1 logs with the design-148 W calibration
    dk sh -c "python scripts/d114_extract.py /run/fcal_w /run/scores_w1.npz '/run/logs_w1:*'" > extract_w1.log 2>&1 || return 1
    grep -q "model F_V n A: \['vnom_n_$((BW + 1))'" extract_w1.log || { echo "W F_V calibration of n not used"; return 1; }
    grep -q "model F_V 0 A: \['vnom_0_$((W0 + 1))'" extract_w1.log || { echo "W F_V calibration of 0 not used"; return 1; }
}
log "d149 $MODE starting (repo $(cat repo_commit.txt), conditions $CONDS, two jobs per GPU)"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cmp -s image-id.txt "$td/d140/run/image-id.txt" || fail "simdist image differs from design 140"
# ---- W logs of G ----
for X in $CONDS; do
    (
        cd "$D/c_$X" || exit 1
        cond "$X"
        [[ -s gs_wclass.json && -s gs_w_done.txt ]] && exit 0
        dk python scripts/d149_gs.py alltrig "$X" > jobs_g1.txt 2> gs_trig.err || { echo "c_$X alltrig: $(tail -2 gs_trig.err)" > gs_fail.txt; exit 1; }
        runlines jobs_g1.txt "$NUI"
        (($(fin jobs_g1.txt) == $(grep -c . jobs_g1.txt))) || { echo "c_$X W first-set logs" > gs_fail.txt; exit 1; }
        if [[ -s jobs_g1.txt ]]; then score_w1 > score_w1.txt 2>&1 || { echo "c_$X W scoring: $(cat score_w1.txt)" > gs_fail.txt; exit 1; }; fi
        dk python scripts/d149_gs.py woffs "$X" > jobs_g2.txt 2> gs_woffs.err || { echo "c_$X W class: $(tail -2 gs_woffs.err)" > gs_fail.txt; exit 1; }
        runlines jobs_g2.txt "$NUI"
        (($(fin jobs_g2.txt) == $(grep -c . jobs_g2.txt))) || { echo "c_$X W offset logs" > gs_fail.txt; exit 1; }
        if [[ -s jobs_g2.txt ]]; then score_w1 > score_w1.txt 2>&1 || { echo "c_$X W scoring (offsets): $(cat score_w1.txt)" > gs_fail.txt; exit 1; }; fi
        if [[ -d logs_w1 ]]; then
            dk python scripts/d129_restand_check.py 'logs_w1/*' > restand_w1.txt 2>&1
            grep -q '^R ok' restand_w1.txt || grep -q '^R FAIL (0 of 0 later' restand_w1.txt || { echo "c_$X W re-stand" > gs_fail.txt; exit 1; }
        fi
        date -Iseconds > gs_w_done.txt
    ) &
done
wait
bad=""; for X in $CONDS; do [[ -s $D/c_$X/gs_w_done.txt ]] || bad="$bad $X ($(cat "$D/c_$X/gs_fail.txt" 2> /dev/null))"; done
[[ -z $bad ]] || fail "W stage:$bad"
log "W logs done: $(for X in $CONDS; do echo -n "$X $(grep -c . "$D/c_$X/jobs_g1.txt")+$(grep -c . "$D/c_$X/jobs_g2.txt"); "; done)"
# ---- G plan, evaluations, cells ----
for X in $CONDS; do
    cd "$D/c_$X" || exit 1
    cond "$X"
    export D140_NUI="$NUI" D134_NUI_N="$NUI"
    dk python scripts/d149_gs.py plan "$X" > gs_plan.txt 2>&1 || fail "c_$X G plan: $(tail -3 gs_plan.txt)"
    evrun evals_g.txt
    while read -r line; do [[ -n $line ]] && { set -- $line; [[ -s eval/$6/$8/$3_$5_s$9/finished.txt ]] || fail "c_$X G evaluation $3 unit $8"; }; done < evals_g.txt
    dk python scripts/d149_gs.py guards "$X" > guard_cells_g.txt || fail "c_$X guards"
    while read -r cell cap; do
        docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=0.721348" -e D96_CONDS=$C -e "D127_UNITS=0 1" -v "$PWD:/run" -w /run/scripts simdist:latest \
            python d127_guard.py /run "$cell-d128_g_ens" "$OFF" /run "$cell-d95_k028_ens" /run "$cell-d122_t030_ens" "$cap" >> guard_g.txt 2>&1 || fail "c_$X guard $cell"
    done < guard_cells_g.txt
    python3 scripts/d140_check.py evals "$X" "$OFF" > check_evals_g.txt || fail "c_$X evaluation check: $(tail -3 check_evals_g.txt)"
    dk python scripts/d149_gs.py cells "$X" > gs_cells.txt 2>&1 || fail "c_$X cells: $(tail -3 gs_cells.txt)"
done
cd "$root" || exit 1
log "G done: $(for X in $CONDS; do echo -n "$X $(head -1 "$D/c_$X/gs_plan.txt" | cut -c1-90); "; done)"
# ---- alone-rerun audit of this stage's own two-per-GPU outputs ----
A=$root/alone_audit$TAG; mkdir -p "$A"
python3 - "$D" "$CONDS" "$REF" > "$A/sample.txt" <<'EOF' || fail "audit sampling"
import os, random, sys
D, conds, ref = sys.argv[1], sys.argv[2].split(), sys.argv[3]
logs, evs = [], []
for c in conds:
    r = f"{D}/c_{c}"
    for f in ("jobs_g1.txt", "jobs_g2.txt"):
        for l in open(f"{r}/{f}") if os.path.exists(f"{r}/{f}") else []:
            w = l.split()
            if len(w) > 3 and os.path.isfile(f"{r}/{w[0]}/{w[3]}/finished.txt"):
                logs.append((c, l.strip()))
    for l in open(f"{r}/evals_g.txt") if os.path.exists(f"{r}/evals_g.txt") else []:
        w = l.split()
        e = "eval/%s/%s/%s_%s_s%s" % (w[5], w[7], w[2], w[4], w[8])
        if os.path.isfile(f"{r}/{e}/planner_eval.json") and not os.path.exists(f"{ref}/c_{c}/{e}"):
            evs.append((c, l.strip()))
logs, evs = sorted(set(logs)), sorted(set(evs))
rng = random.Random(149)
for c, l in rng.sample(logs, min(4, len(logs))):
    print("log", c, l)
for c, l in rng.sample(evs, min(8, len(evs))):
    print("eval", c, l)
print(f"# drawn with random.Random(149) from {len(logs)} log jobs and {len(evs)} new evaluations of this stage")
EOF
args=()
while read -r kind X rest; do
    [[ $kind == \#* ]] && continue
    r=$A/c_$X
    if [[ ! -d $r/scripts ]]; then mkdir -p "$r/eval"; cp -r "$D/c_$X/scripts" "$r/"; mkdir -p "$r/checkpoints"; cp -rl "$D/c_$X/checkpoints/students" "$r/checkpoints/"; fi
    nui=$(cd "$D/c_$X" && cond "$X" && echo "$NUI")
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
if ((${#args[@]})); then
    docker run --rm -e D142_TOL=1.0 -e "D142_RET_ONLY=${D142_RET_ONLY:-}" -v "$D:/d:ro" -v "$A:/a:ro" -v "$root/scripts:/s:ro" simdist:latest python /s/d142_alone_cmp.py "${args[@]}" > "$A/compare.txt" 2>&1 \
        || fail "alone audit: $(tail -1 "$A/compare.txt")"
else
    echo "ALONE AUDIT nothing to rerun (no new log jobs or evaluations)" > "$A/compare.txt"
fi
log "alone audit: $(tail -1 "$A/compare.txt")"
{
    echo "PHYSX log slot runs with the error (logs_w1): $(ls "$D"/c_*/logs_w1/*/s0[0-9]*/run.log 2> /dev/null | xargs -r grep -lE "$PAT" | wc -l) of $(ls -d "$D"/c_*/logs_w1/*/s0[0-9]* 2> /dev/null | wc -l)"
    echo "PHYSX renamed outputs $(grep -c -- '->' physx_retry.txt 2> /dev/null || echo 0), solo retries $(grep -c 'solo retry' physx_retry.txt 2> /dev/null || echo 0)"
} > "physx$TAG.txt"
rep=report_${MODE#stage}.txt
if [[ -n ${D149_TW_FILE:-} ]]; then  # stage B: wait for the design-146 flag (0 or 1) before the report
    [[ $(cat "$D149_TW_FILE" 2> /dev/null) == [01] ]] || log "report waits for the design-146 flag in $D149_TW_FILE"
    until [[ $(cat "$D149_TW_FILE" 2> /dev/null) == [01] ]]; do sleep 300; done
    D149_TW=$(cat "$D149_TW_FILE")
fi
docker run --rm -e "D149_CONDS=$CONDS" -e "D149_TW=${D149_TW:-}" -v "$D:/r" -w /r/run simdist:latest python scripts/d149_gs.py "$MODE" /r > "$rep" 2>&1 || fail "$MODE report: $(tail -3 "$rep")"
date -Iseconds > "finished_${MODE#stage}.txt"
log "$MODE finished: $(grep '^VERDICT' "$rep")"
