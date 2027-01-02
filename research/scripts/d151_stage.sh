#!/usr/bin/env bash
# Design 151 (registered) FS stage (gpu1): the fall-triggered switch FS = G + the fall trigger (m = 6) on condition roots where the
# design-149 G stage already ran (gs.json, gs_trig.json, logs_w1, scores_w1.npz present): stage A td/d151/a/c_X (hard-link copies of
# td/d149/a/c_X, dev 0 n h1 h2 d1 d2), stage B td/d151/c_X (test t1 t2 t3 t4 h3, fresh seeds). Same steps as d149_stage_a.sh with
# d149_gs.py run under D149_FALLS=6 D149_PFX=fs D149_EVALS=evals_fs.txt D149_WDIR=logs_w2 D149_WSC=scores_w2.npz D149_WHAVE=logs_w1
# (W logs TW or G already walked are reused; the others are walked into logs_w2 and scored with the same W calibration into
# scores_w2.npz); files jobs_f1/2.txt, fs_*.json, evals_fs.txt, guard_cells_fs.txt, check_evals_fs.txt, fs_cells.txt; alone-rerun
# audit of this stage's own outputs (random.Random(151)); report d151_report.py MODE -> report_fs_${MODE#stage}.txt.
# Options: D151_A (root, default td/d151/a), D151_CONDS, D151_SEED_BASE, D151_OFF (default 140000), D151_W0 / D151_WNB (W calibration
# bases, default 348000 / 348100), D151_REF (design folder whose evaluations count as not new, default td/d149/a), D151_TAG, D151_MODE
# (stagea | stageb). Usage (in the run folder): bash scripts/d151_stage.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
TAG=${D151_TAG:-}; MODE=${D151_MODE:-stagea}
exec 9>"driver_fs$TAG.lock"; flock -n 9 || { echo "driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td; D=${D151_A:-$td/d151/a}
CONDS=${D151_CONDS:-0 n h1 h2 d1 d2}
export D54_LOCKDIR=$td/d107/run D54_PER_GPU=2 SPEEDS="0.9 1.2"
if [[ -n ${D151_SEED_BASE:-} ]]; then export D140_SEED_BASE=$D151_SEED_BASE; else unset D140_SEED_BASE; fi  # stage A: 140000
OFF=${D151_OFF:-140000}; REF=${D151_REF:-$td/d149/a}
W0=${D151_W0:-348000}; WNB=${D151_WNB:-348100}  # W calibration bases (stage A: design 148's)
export D149_FALLS=6 D149_PFX=fs D149_EVALS=evals_fs.txt D149_WDIR=logs_w2 D149_WSC=scores_w2.npz D149_WHAVE=logs_w1
PAT='fail to launch|Cuda context manager error'
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
dk() { docker run --rm --user "$(id -u):$(id -g)" -e D132_VOTE=3 -e D130_DROP06=/run/drop06.txt -e D136_ALL_ENS=1 -e "D140_SEED_BASE=${D140_SEED_BASE:-}" -e "D149_OFF=$OFF" -e D149_FALLS -e D149_PFX -e D149_EVALS -e D149_WDIR -e D149_WSC -e D149_WHAVE -v "$PWD:/run" -w /run simdist:latest "$@"; }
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
score_w2() {  # in a condition root (BW set): the logs_w2 logs with the same W calibration
    dk sh -c "python scripts/d114_extract.py /run/fcal_w /run/scores_w2.npz '/run/logs_w2:*'" > extract_w2.log 2>&1 || return 1
    grep -q "model F_V n A: \['vnom_n_$((BW + 1))'" extract_w2.log || { echo "W F_V calibration of n not used"; return 1; }
    grep -q "model F_V 0 A: \['vnom_0_$((W0 + 1))'" extract_w2.log || { echo "W F_V calibration of 0 not used"; return 1; }
}
log "d151 FS $MODE starting (repo $(cat repo_commit.txt), conditions $CONDS, two jobs per GPU)"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cmp -s image-id.txt "$td/d140/run/image-id.txt" || fail "simdist image differs from design 140"
# ---- W logs of FS (G must be done) ----
for X in $CONDS; do [[ -s $D/c_$X/gs.json && -s $D/c_$X/gs_trig.json ]] || fail "c_$X: G not done"; done
for X in $CONDS; do
    (
        cd "$D/c_$X" || exit 1
        cond "$X"
        [[ -s fs_wclass.json && -s fs_w_done.txt ]] && exit 0
        dk python scripts/d149_gs.py alltrig "$X" > jobs_f1.txt 2> fs_trig.err || { echo "c_$X alltrig: $(tail -2 fs_trig.err)" > fs_fail.txt; exit 1; }
        runlines jobs_f1.txt "$NUI"
        (($(fin jobs_f1.txt) == $(grep -c . jobs_f1.txt))) || { echo "c_$X W first-set logs" > fs_fail.txt; exit 1; }
        if [[ -s jobs_f1.txt ]]; then score_w2 > score_w2.txt 2>&1 || { echo "c_$X W scoring: $(cat score_w2.txt)" > fs_fail.txt; exit 1; }; fi
        dk python scripts/d149_gs.py woffs "$X" > jobs_f2.txt 2> fs_woffs.err || { echo "c_$X W class: $(tail -2 fs_woffs.err)" > fs_fail.txt; exit 1; }
        runlines jobs_f2.txt "$NUI"
        (($(fin jobs_f2.txt) == $(grep -c . jobs_f2.txt))) || { echo "c_$X W offset logs" > fs_fail.txt; exit 1; }
        if [[ -s jobs_f2.txt ]]; then score_w2 > score_w2.txt 2>&1 || { echo "c_$X W scoring (offsets): $(cat score_w2.txt)" > fs_fail.txt; exit 1; }; fi
        if [[ -d logs_w2 ]]; then
            dk python scripts/d129_restand_check.py 'logs_w2/*' > restand_w2.txt 2>&1
            grep -q '^R ok' restand_w2.txt || grep -q '^R FAIL (0 of 0 later' restand_w2.txt || { echo "c_$X W re-stand" > fs_fail.txt; exit 1; }
        fi
        date -Iseconds > fs_w_done.txt
    ) &
done
wait
bad=""; for X in $CONDS; do [[ -s $D/c_$X/fs_w_done.txt ]] || bad="$bad $X ($(cat "$D/c_$X/fs_fail.txt" 2> /dev/null))"; done
[[ -z $bad ]] || fail "W stage:$bad"
log "W logs done: $(for X in $CONDS; do echo -n "$X $(grep -c . "$D/c_$X/jobs_f1.txt")+$(grep -c . "$D/c_$X/jobs_f2.txt"); "; done)"
# ---- FS plan, evaluations, cells ----
for X in $CONDS; do
    cd "$D/c_$X" || exit 1
    cond "$X"
    export D140_NUI="$NUI" D134_NUI_N="$NUI"
    dk python scripts/d149_gs.py plan "$X" > fs_plan.txt 2>&1 || fail "c_$X FS plan: $(tail -3 fs_plan.txt)"
    evrun evals_fs.txt
    while read -r line; do [[ -n $line ]] && { set -- $line; [[ -s eval/$6/$8/$3_$5_s$9/finished.txt ]] || fail "c_$X FS evaluation $3 unit $8"; }; done < evals_fs.txt
    dk python scripts/d149_gs.py guards "$X" > guard_cells_fs.txt || fail "c_$X guards"
    while read -r cell cap; do
        docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=0.721348" -e D96_CONDS=$C -e "D127_UNITS=0 1" -v "$PWD:/run" -w /run/scripts simdist:latest \
            python d127_guard.py /run "$cell-d128_g_ens" "$OFF" /run "$cell-d95_k028_ens" /run "$cell-d122_t030_ens" "$cap" >> guard_fs.txt 2>&1 || fail "c_$X guard $cell"
    done < guard_cells_fs.txt
    python3 scripts/d140_check.py evals "$X" "$OFF" > check_evals_fs.txt || fail "c_$X evaluation check: $(tail -3 check_evals_fs.txt)"
    dk python scripts/d149_gs.py cells "$X" > fs_cells.txt 2>&1 || fail "c_$X cells: $(tail -3 fs_cells.txt)"
done
cd "$root" || exit 1
log "FS done: $(for X in $CONDS; do echo -n "$X $(head -1 "$D/c_$X/fs_plan.txt" | cut -c1-90); "; done)"
# ---- alone-rerun audit of this stage's own two-per-GPU outputs ----
A=$root/alone_audit_fs$TAG; mkdir -p "$A"
python3 - "$D" "$CONDS" "$REF" > "$A/sample.txt" <<'EOF' || fail "audit sampling"
import os, random, sys
D, conds, ref = sys.argv[1], sys.argv[2].split(), sys.argv[3]
logs, evs = [], []
for c in conds:
    r = f"{D}/c_{c}"
    for f in ("jobs_f1.txt", "jobs_f2.txt"):
        for l in open(f"{r}/{f}") if os.path.exists(f"{r}/{f}") else []:
            w = l.split()
            if len(w) > 3 and os.path.isfile(f"{r}/{w[0]}/{w[3]}/finished.txt"):
                logs.append((c, l.strip()))
    for l in open(f"{r}/evals_fs.txt") if os.path.exists(f"{r}/evals_fs.txt") else []:
        w = l.split()
        e = "eval/%s/%s/%s_%s_s%s" % (w[5], w[7], w[2], w[4], w[8])
        if os.path.isfile(f"{r}/{e}/planner_eval.json") and not os.path.exists(f"{ref}/c_{c}/{e}"):
            evs.append((c, l.strip()))
logs, evs = sorted(set(logs)), sorted(set(evs))
rng = random.Random(151)
for c, l in rng.sample(logs, min(4, len(logs))):
    print("log", c, l)
for c, l in rng.sample(evs, min(8, len(evs))):
    print("eval", c, l)
print(f"# drawn with random.Random(151) from {len(logs)} log jobs and {len(evs)} new evaluations of this stage")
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
    docker run --rm -e D142_TOL=1.0 -v "$D:/d:ro" -v "$A:/a:ro" -v "$root/scripts:/s:ro" simdist:latest python /s/d142_alone_cmp.py "${args[@]}" > "$A/compare.txt" 2>&1 \
        || fail "alone audit: $(tail -1 "$A/compare.txt")"
else
    echo "ALONE AUDIT nothing to rerun (no new log jobs or evaluations)" > "$A/compare.txt"
fi
log "alone audit: $(tail -1 "$A/compare.txt")"
{
    echo "PHYSX log slot runs with the error (logs_w2, current slots): $(ls "$D"/c_*/logs_w2/*/s0[0-9]/run.log 2> /dev/null | xargs -r grep -lE "$PAT" | wc -l) of $(ls -d "$D"/c_*/logs_w2/*/s0[0-9] 2> /dev/null | wc -l)"
    echo "PHYSX renamed outputs $(grep -c -- '->' physx_retry.txt 2> /dev/null || echo 0), solo retries $(grep -c 'solo retry' physx_retry.txt 2> /dev/null || echo 0)"
} > "physx_fs$TAG.txt"
rep=report_fs_${MODE#stage}.txt
docker run --rm -e "D151_CONDS=$CONDS" -v "$D:/r" -w /r/run simdist:latest python scripts/d151_report.py "$MODE" /r > "$rep" 2>&1 || fail "$MODE report: $(tail -3 "$rep")"
date -Iseconds > "finished_fs_${MODE#stage}.txt"
log "$MODE finished: $(grep '^VERDICT' "$rep")"
