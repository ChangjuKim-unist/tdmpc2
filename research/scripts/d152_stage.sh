#!/usr/bin/env bash
# Design 152 (registered) S stage (gpu1): the single sequential test S (d152_s.py) on condition roots where the reference method ran
# (gs.json, gs_trig.json; with D152_REF=FS also fs.json, fs_trig.json): stage A td/d152/a/c_X (hard-link copies of td/d151/a/c_X, dev
# 0 n h1 h2 d1 d2), stage B td/d152/c_X (test t1 t2 t3 t4 h3, fresh seeds). Steps per condition: d152_s.py need (s_dec.json, R logs S
# needs that are not in logs/ -> jobs_s.txt, walked into logs_s, re-stand), scoring of logs_s with the condition's R calibration (fcal ->
# scores_s.npz; before it, in every root, a reproduction check: one first-set log scored again must equal scores.npz), d152_s.py los -> the range of every
# S cap route (ranges_s.txt: ranges.txt, else the reuse pool D152_REUSE in order, else a new range dNEW_kXXX trained in this run folder
# with the design-142 recipe), d152_s.py plan (s_plan.json, evals_s.txt), evaluations (two per GPU, then solo retry), guard composites
# (d127_guard), evaluation check, d152_s.py cells (checks, s.json); alone-rerun audit of this stage's own outputs (random.Random(152));
# report d152_s.py MODE -> report_s_${MODE#stage}.txt.
# Options: D152_A (root, default td/d152/a), D152_CONDS, D152_SEED_BASE, D152_OFF (default 140000), D152_REF (G | FS, required),
# D152_AREF (design folder whose evaluations count as not new in the audit, default td/d151/a), D152_REUSE, D152_NEW (default 152),
# D152_TAG, D152_MODE (stagea | stageb). Usage (in the run folder): D152_REF=G|FS bash scripts/d152_stage.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
TAG=${D152_TAG:-}; MODE=${D152_MODE:-stagea}
exec 9>"driver_s$TAG.lock"; flock -n 9 || { echo "driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td; D=${D152_A:-$td/d152/a}
CONDS=${D152_CONDS:-0 n h1 h2 d1 d2}
REF=${D152_REF:?D152_REF=G or FS}
[[ $REF == G || $REF == FS ]] || { echo "D152_REF must be G or FS"; exit 1; }
export D54_LOCKDIR=$td/d107/run D54_PER_GPU=2 SPEEDS="0.9 1.2"
if [[ -n ${D152_SEED_BASE:-} ]]; then export D140_SEED_BASE=$D152_SEED_BASE; else unset D140_SEED_BASE; fi  # stage A: 140000
OFF=${D152_OFF:-140000}; AREF=${D152_AREF:-$td/d151/a}
REUSE=${D152_REUSE:-95 96 97 128 130 132 134h1 139 140 141 149 151}; NEW=${D152_NEW:-152}
S="71 72 73 74 75 76"
PAT='fail to launch|Cuda context manager error'
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
dk() { docker run --rm --user "$(id -u):$(id -g)" -e D132_VOTE=3 -e D130_DROP06=/run/drop06.txt -e D136_ALL_ENS=1 -e "D140_SEED_BASE=${D140_SEED_BASE:-}" -e "D152_OFF=$OFF" -e "D152_REF=$REF" -v "$PWD:/run" -w /run simdist:latest "$@"; }
cond() { read -r I C SET CALSRC NUI <<< "$(python3 scripts/d140_lib.py cond "$1")"; [[ $NUI == - ]] && NUI=; return 0; }  # 0: the audit uses "cond X && echo"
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
repro_s() {  # in a condition root (cond set): one first-set log scored again with the R calibration must equal scores.npz
    local ref
    ref=$(head -1 logs_phase1.txt | awk '{print $2}')
    dk sh -c "python scripts/d114_extract.py /run/fcal /run/scores_s_repro.npz '/run/logs:$ref'" > extract_s_repro.log 2>&1 || { echo "reproduction scoring failed"; return 1; }
    dk python scripts/d152_s.py repro "$X" "$ref" > repro_s.txt 2>&1 || { echo "reproduction check: $(tail -1 repro_s.txt)"; return 1; }
}
score_s() {  # in a condition root (cond set): the logs_s logs with the condition's R calibration
    local fc
    case $CALSRC in std) fc=$([[ $C == n ]] && echo 486 || echo 487);; d134h1) fc=293;; d134h2) fc=723;; new) fc=$((1700 + I));; esac
    dk sh -c "python scripts/d114_extract.py /run/fcal /run/scores_s.npz '/run/logs_s:*'" > extract_s.log 2>&1 || return 1
    grep -q "model F_V $C A: .*vnom_${C}_$fc" extract_s.log || { echo "F_V calibration of $C not used"; return 1; }
}
log "d152 S $MODE starting (repo $(cat repo_commit.txt), reference $REF, conditions $CONDS, two jobs per GPU)"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cmp -s image-id.txt "$td/d140/run/image-id.txt" || fail "simdist image differs from design 140"
for X in $CONDS; do
    [[ -s $D/c_$X/gs.json && -s $D/c_$X/gs_trig.json ]] || fail "c_$X: G not done"
    [[ $REF == G ]] || [[ -s $D/c_$X/fs.json && -s $D/c_$X/fs_trig.json ]] || fail "c_$X: FS not done"
done
# ---- S decisions and the R logs S needs ----
for X in $CONDS; do
    (
        cd "$D/c_$X" || exit 1
        cond "$X"
        [[ -s s_logs_done.txt ]] && exit 0
        repro_s > repro_fail.txt 2>&1 || { echo "c_$X scoring reproduction: $(cat repro_fail.txt)" > s_fail.txt; exit 1; }
        dk python scripts/d152_s.py need "$X" > jobs_s.txt 2> s_need.err || { echo "c_$X need: $(tail -2 s_need.err)" > s_fail.txt; exit 1; }
        runlines jobs_s.txt "$NUI"
        (($(fin jobs_s.txt) == $(grep -c . jobs_s.txt))) || { echo "c_$X S logs" > s_fail.txt; exit 1; }
        if [[ -s jobs_s.txt ]]; then
            score_s > score_s.txt 2>&1 || { echo "c_$X S scoring: $(cat score_s.txt)" > s_fail.txt; exit 1; }
            dk python scripts/d129_restand_check.py 'logs_s/*' > restand_s.txt 2>&1
            grep -q '^R ok' restand_s.txt || grep -q '^R FAIL (0 of 0 later' restand_s.txt || { echo "c_$X S re-stand" > s_fail.txt; exit 1; }
        fi
        date -Iseconds > s_logs_done.txt
    ) &
done
wait
bad=""; for X in $CONDS; do [[ -s $D/c_$X/s_logs_done.txt ]] || bad="$bad $X ($(cat "$D/c_$X/s_fail.txt" 2> /dev/null))"; done
[[ -z $bad ]] || fail "S logs:$bad"
log "S logs done: $(for X in $CONDS; do echo -n "$X $(grep -c . "$D/c_$X/jobs_s.txt"); "; done)"
# ---- ranges of S's cap routes (reuse pool, else new ranges trained here) ----
: > retrain_s_ranges.txt
for X in $CONDS; do
    cd "$D/c_$X" || exit 1
    dk python scripts/d152_s.py los "$X" > los_s.txt 2> los_s.err || fail "c_$X los: $(tail -2 los_s.err)"
    python3 - "$td" "$NEW" "$REUSE" >> "$root/retrain_s_ranges.txt" <<'EOF' || fail "c_$X ranges"
import os, sys
td, new, reuse = sys.argv[1], sys.argv[2], sys.argv[3].split()
have = {l.split()[0]: l.split()[2] for l in open("ranges.txt")} if os.path.isfile("ranges.txt") else {}
out = []
for lo in [l.strip() for l in open("los_s.txt") if l.strip()]:
    k = "k%03d" % round(float(lo) * 100)
    if lo in have:
        p = have[lo]
    else:
        ds = [d for d in reuse if os.path.isfile("%s/d%s/run/checkpoints/students/d%s_%s_p4_76/params.pkl" % (td, d, d, k))]
        p = "d%s_%s" % (ds[0], k) if ds else "d%s_%s" % (new, k)
        if not ds:
            print("%s %s" % (lo, p))
    out.append("%s %.2f %s" % (lo, float(lo) + 0.10, p))
open("ranges_s.txt", "w").write("".join(x + "\n" for x in out))
EOF
done
cd "$root" || exit 1
sort -u retrain_s_ranges.txt -o retrain_s_ranges.txt
if [[ -s retrain_s_ranges.txt ]]; then
    export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
    j=()
    while read -r lo p; do hi=$(python3 -c "print('%.2f' % ($lo + 0.10))"); for s in 1 2 3 4; do j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); done; done < retrain_s_ranges.txt
    printf '%s\n' "${j[@]}" > retrain_s.txt
    printf '%s\n' "${j[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh
    while read -r lo p; do
        hi=$(python3 -c "print('%.2f' % ($lo + 0.10))"); tag=$(python3 -c "print('%03d_%03d' % (round($lo * 100), round($hi * 100)))")
        for s in 1 2 3 4; do
            grep -q "D81 PPO seed $s" ${p}_p${s}_$tag/dr/train.*.log && ls ${p}_p${s}_$tag/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || fail "PPO check ${p}_p$s"
            for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || fail "missing student ${p}_p${s}_$u"; done
        done
    done < retrain_s_ranges.txt
fi
log "ranges: $(for X in $CONDS; do echo -n "$X $(awk '{print $3}' "$D/c_$X/ranges_s.txt" | tr '\n' ' '); "; done) new $(awk '{print $2}' retrain_s_ranges.txt | tr '\n' ' ')"
for X in $CONDS; do
    r=$D/c_$X
    while read -r lo hi p; do
        src=$td/${p%%_*}/run/checkpoints/students; [[ ${p%%_*} == d$NEW ]] && src=$root/checkpoints/students
        for s in 1 2 3 4; do for u in $S; do
            x=${p}_p${s}_$u
            [[ -s $r/checkpoints/students/$x/params.pkl ]] || cp -rl "$src/$x" "$r/checkpoints/students/" 2> /dev/null || cp -r "$src/$x" "$r/checkpoints/students/"
            [[ -s $r/checkpoints/students/$x/params.pkl ]] || fail "c_$X: range student $x missing"
        done; done
    done < "$r/ranges_s.txt"
done
# ---- S plan, evaluations, cells ----
for X in $CONDS; do
    cd "$D/c_$X" || exit 1
    cond "$X"
    export D140_NUI="$NUI" D134_NUI_N="$NUI"
    dk python scripts/d152_s.py plan "$X" > s_plan.txt 2>&1 || fail "c_$X S plan: $(tail -3 s_plan.txt)"
    evrun evals_s.txt
    while read -r line; do [[ -n $line ]] && { set -- $line; [[ -s eval/$6/$8/$3_$5_s$9/finished.txt ]] || fail "c_$X S evaluation $3 unit $8"; }; done < evals_s.txt
    dk python scripts/d152_s.py guards "$X" > guard_cells_s.txt || fail "c_$X guards"
    while read -r cell cap; do
        docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=0.721348" -e D96_CONDS=$C -e "D127_UNITS=0 1" -v "$PWD:/run" -w /run/scripts simdist:latest \
            python d127_guard.py /run "$cell-d128_g_ens" "$OFF" /run "$cell-d95_k028_ens" /run "$cell-d122_t030_ens" "$cap" >> guard_s.txt 2>&1 || fail "c_$X guard $cell"
    done < guard_cells_s.txt
    python3 scripts/d140_check.py evals "$X" "$OFF" > check_evals_s.txt || fail "c_$X evaluation check: $(tail -3 check_evals_s.txt)"
    dk python scripts/d152_s.py cells "$X" > s_cells.txt 2>&1 || fail "c_$X cells: $(tail -3 s_cells.txt)"
done
cd "$root" || exit 1
log "S done: $(for X in $CONDS; do echo -n "$X $(head -1 "$D/c_$X/s_plan.txt" | cut -c1-110); "; done)"
# ---- alone-rerun audit of this stage's own two-per-GPU outputs ----
A=$root/alone_audit_s$TAG; mkdir -p "$A"
python3 - "$D" "$CONDS" "$AREF" > "$A/sample.txt" <<'EOF' || fail "audit sampling"
import os, random, sys
D, conds, ref = sys.argv[1], sys.argv[2].split(), sys.argv[3]
logs, evs = [], []
for c in conds:
    r = f"{D}/c_{c}"
    for l in open(f"{r}/jobs_s.txt") if os.path.exists(f"{r}/jobs_s.txt") else []:
        w = l.split()
        if len(w) > 3 and os.path.isfile(f"{r}/{w[0]}/{w[3]}/finished.txt"):
            logs.append((c, l.strip()))
    for l in open(f"{r}/evals_s.txt") if os.path.exists(f"{r}/evals_s.txt") else []:
        w = l.split()
        e = "eval/%s/%s/%s_%s_s%s" % (w[5], w[7], w[2], w[4], w[8])
        if os.path.isfile(f"{r}/{e}/planner_eval.json") and not os.path.exists(f"{ref}/c_{c}/{e}"):
            evs.append((c, l.strip()))
logs, evs = sorted(set(logs)), sorted(set(evs))
rng = random.Random(152)
for c, l in rng.sample(logs, min(4, len(logs))):
    print("log", c, l)
for c, l in rng.sample(evs, min(8, len(evs))):
    print("eval", c, l)
print(f"# drawn with random.Random(152) from {len(logs)} log jobs and {len(evs)} new evaluations of this stage")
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
    echo "PHYSX log slot runs with the error (logs_s, current slots): $(ls "$D"/c_*/logs_s/*/s0[0-9]/run.log 2> /dev/null | xargs -r grep -lE "$PAT" | wc -l) of $(ls -d "$D"/c_*/logs_s/*/s0[0-9] 2> /dev/null | wc -l)"
    echo "PHYSX renamed outputs $(grep -c -- '->' physx_retry.txt 2> /dev/null || echo 0), solo retries $(grep -c 'solo retry' physx_retry.txt 2> /dev/null || echo 0)"
} > "physx_s$TAG.txt"
rep=report_s_${MODE#stage}.txt
docker run --rm -e "D152_CONDS=$CONDS" -e "D152_REF=$REF" -v "$D:/r" -w /r/run simdist:latest python scripts/d152_s.py "$MODE" /r > "$rep" 2>&1 || fail "$MODE report: $(tail -3 "$rep")"
date -Iseconds > "finished_s_${MODE#stage}.txt"
log "$MODE finished: $(grep '^VERDICT' "$rep")"
