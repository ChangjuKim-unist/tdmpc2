#!/usr/bin/env bash
# Design 152 (registered) stage B orchestrator (gpu1 td/d152/run; only after stage A passed): the verdict of the single sequential test
# S against the reference method (v3 = G, or v4 = FS if design 151 passed; td/d152/a/run/ref.txt) on fresh sessions of the test
# nuisances (t1 t2 t3 t4 h3) x 12 faults, one session per cell. The design-151 stage-B driver with a new seed base 400000 (session seeds
# 414011-423766), evaluation offset 152000, range runs + design 151 and new prefix d152_, then:
#   0 checks (image, seed scan for 414000-423999 outside this stage, draws), 1 frozen method (design-141 form, PhysX retry loop v2 and
#   alone-rerun rounds as design 151), 2 W students / W calibration copied, d147_run.sh (rule E', TW's W logs, ET record), 3 G
#   (d149_stage_a.sh, report mode stageb, D149_TW=0 -> report_b.txt, record), 4 FS only when the reference is FS (d151_stage.sh,
#   D151_MODE=stageb -> report_fs_b.txt, record), 5 S (d152_stage.sh, D152_MODE=stageb -> report_s_b.txt = the design-152 verdict).
# Usage (in td/d152/run): bash scripts/d152_stage_b.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 8>driver_b.lock; flock -n 8 || { echo "stage-B driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td; D=$td/d152
[[ $root == "$D/run" ]] || { echo "run in $D/run (range students are found under td/d152/run)"; exit 1; }
[[ -s $D/a/run/finished_s_a.txt ]] && grep -q "^VERDICT .* -> PASS" "$D/a/run/report_s_a.txt" || { echo "stage A has not passed"; exit 1; }
REF=$(cat "$D/a/run/ref.txt"); [[ $REF == G || $REF == FS ]] || { echo "reference of stage A unknown"; exit 1; }
CONDS="t1 t2 t3 t4 h3"
export D54_LOCKDIR=$td/d107/run D54_PER_GPU=2
export D142_RET_ONLY=1  # main-session audit rule (2027-01-02, before stage B data): a return-only mismatch is recorded, not blocking
export D140_SEED_BASE=400000 D140_OFF=152000 D140_ARMS=oracle D140_CAL_FROM=$td/d140 D140_REUSE="95 96 97 128 130 132 134h1 139 140 141 149 151" D140_NEW=152
S="71 72 73 74 75 76"
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
loop_alive() { [[ -s retry1.pid ]] && kill -0 "$(cat retry1.pid)" 2> /dev/null; }
loop_stop() {  # a loop left by an earlier start, or paused for the alone reruns; waits until it is gone
    local i; if loop_alive; then kill "$(cat retry1.pid)"; for i in $(seq 20); do loop_alive || break; sleep 1; done; fi; }
loop_start() {  # 8>&-: the loop must not hold driver_b.lock
    loop_alive && return 0
    (nohup bash "$root/scripts/d142_physx_retry2.sh" "$D" "$D140_OFF" 8>&- >> physx_retry.out 2>&1 < /dev/null & echo $! > retry1.pid); }
PAT='fail to launch|Cuda context manager error'
nui_of() { local x; x=$(python3 scripts/d140_lib.py cond "$1" | awk '{print $5}'); [[ $x == - ]] && x=; echo "$x"; }
running() {  # job line, condition dir: true if a scheduler of this job line already runs there (e.g. one the retry loop resubmitted)
    local p; for p in $(pgrep -f "d54_slot_t.sh $1\$"); do [[ $(readlink "/proc/$p/cwd" 2> /dev/null) == "$2" ]] && return 0; done; return 1; }
solo_rerun() {  # condition: its unfinished log jobs (logs_phase1/2.txt) and evaluations (evals_*.txt), alone, PhysX outputs renamed first
    local c=$1 r=$D/c_$1 nui line n s e t
    local -A seen=()  # a job line listed twice (evals_fixed.txt and evals_method.txt) is started once
    nui=$(nui_of "$c")
    for f in "$r"/logs_phase1.txt "$r"/logs_phase2.txt; do
        [[ -f $f ]] || continue
        while read -r line; do
            [[ -n $line && -z ${seen[$line]:-} ]] || continue; seen[$line]=1
            set -- $line; n=$2
            [[ -s $r/logs/$n/finished.txt ]] && continue
            running "$line" "$r" && { echo "$(date -Iseconds) $c: already rerunning: $line" >> physx_retry.txt; continue; }
            for s in "$r/logs/$n"/s0[0-9]; do
                if [[ -d $s ]] && grep -qsE "$PAT" "$s/run.log"; then t=$(date +%s); mv "$s" "$s.physxTS$t" && echo "$(date -Iseconds) renamed ${s#$D/} -> $(basename "$s").physxTS$t (PhysX GPU error)" >> physx_retry.txt; fi
            done
            echo "$(date -Iseconds) solo rerun in $c: $line" >> physx_retry.txt
            (cd "$r" && env -u D54_PER_GPU LOGROOT=logs D129_RESTAND=1 D134_NUI_N="$nui" D140_NUI="$nui" bash scripts/d54_slot_t.sh $line < /dev/null > /dev/null 2>&1) &
        done < "$f"
    done
    for f in "$r"/evals_*.txt; do
        [[ -f $f ]] || continue
        while read -r line; do
            [[ -n $line && -z ${seen[$line]:-} ]] || continue; seen[$line]=1
            set -- $line
            [[ $(basename "$1") == d140_ev_job.sh ]] || continue
            e=$r/eval/$6/$8/$3_$5_s$9
            running "$line" "$r" && { echo "$(date -Iseconds) $c: already rerunning: $line" >> physx_retry.txt; continue; }
            if [[ -d $e ]] && grep -qsE "$PAT" "$e"/run*.log; then t=$(date +%s); mv "$e" "$e.physxTS$t" && echo "$(date -Iseconds) renamed ${e#$D/} -> $(basename "$e").physxTS$t (PhysX GPU error)" >> physx_retry.txt; fi
            [[ -s $e/finished.txt && -s $e/planner_eval.json ]] && continue  # after the PhysX test: a finished run may carry the error
            echo "$(date -Iseconds) solo rerun in $c: $line" >> physx_retry.txt
            (cd "$r" && env -u D54_PER_GPU D134_NUI_N="$nui" D140_NUI="$nui" bash scripts/d54_slot_t.sh $line < /dev/null > /dev/null 2>&1) &
        done < "$f"
    done
    wait
}
stage_with_retry() {  # ident|test: d140_cond.sh for the conditions without STAGE_done.txt; after a failed round, the condition's
    local st=$1 round c bad      # unfinished jobs are rerun alone and the stage is run again (at most 2 more rounds)
    for round in 1 2 3; do
        for c in $CONDS; do
            [[ -s $D/c_$c/${st}_done.txt ]] && continue
            (bash "$D/c_$c/scripts/d140_cond.sh" "$c" "$st" 8>&- >> "$D/c_$c/$st.log" 2>&1; x=$?; echo "$(date -Iseconds) $c $st exit $x (round $round)" >> conds.log) &
        done
        wait
        bad=""; for c in $CONDS; do [[ -s $D/c_$c/${st}_done.txt ]] || bad="$bad $c"; done
        [[ -z $bad ]] && return 0
        ((round < 3)) || break
        log "$st stage round $round failed:$bad -> unfinished jobs rerun alone, then $st again"
        loop_stop
        for c in $bad; do solo_rerun "$c" & done
        wait
        loop_start
    done
    fail "$st stage:$bad"
}
log "d152 stage B starting (repo $(cat repo_commit.txt), reference $REF, conditions $CONDS, seed base $D140_SEED_BASE, offset $D140_OFF)"
# ---- part 0: checks ----
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cmp -s image-id.txt "$td/d140/run/image-id.txt" || fail "simdist image differs from design 140"
if [[ ! -s seedscan.txt ]]; then
    find "$td" -mindepth 3 -maxdepth 5 -type d -regextype posix-extended -regex '.*/[a-z0-9]+_[0n]_(41[4-9]|42[0-3])[0-9]{3}' ! -path "$D/c_*" > seedscan.tmp 2> /dev/null
    [[ -s seedscan.tmp ]] && fail "session seeds already used: $(head -3 seedscan.tmp | tr '\n' ' ')"
    echo "no log folder under $td uses a seed in 414000-423999 (outside this stage)" > seedscan.txt
fi
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d140_draws.py > draws.txt || fail "draws"
python3 - <<'EOF' || fail "draws differ from d140_lib.py"
import sys
sys.path.insert(0, "scripts")
import d140_lib as L
got = dict(l.split() for l in open("draws.txt"))
want = {c[0]: c[1] for c in L.CONDS if c[0] in got}
assert got == want and len(got) == 6, (got, want)
EOF
# ---- part 1: frozen method (design-141 form) ----
if [[ ! -s part1_done.txt ]]; then
    loop_stop
    loop_start
    for c in $CONDS; do
        r=$D/c_$c; mkdir -p "$r"
        [[ -d $r/scripts ]] || cp -r scripts "$r/"
    done
    stage_with_retry ident
    log "finished ident stages"
    cat "$D"/c_*/needed.txt | awk '$2 ~ /^d152_/' | sort -u > retrain_ranges.txt
    export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" SPEEDS="0.9 1.2"
    j=()
    while read -r lo p; do hi=$(python3 -c "print('%.2f' % ($lo + 0.10))"); for s in 1 2 3 4; do j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); done; done < retrain_ranges.txt
    printf '%s\n' "${j[@]:-none}" > retrain.txt
    if ((${#j[@]})); then slot "${j[@]}"; fi
    while read -r lo p; do
        hi=$(python3 -c "print('%.2f' % ($lo + 0.10))"); tag=$(python3 -c "print('%03d_%03d' % (round($lo * 100), round($hi * 100)))")
        for s in 1 2 3 4; do
            grep -q "D81 PPO seed $s" ${p}_p${s}_$tag/dr/train.*.log && ls ${p}_p${s}_$tag/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || fail "PPO check ${p}_p$s"
            for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || fail "missing student ${p}_p${s}_$u"; done
        done
    done < retrain_ranges.txt
    log "finished retraining ($(grep -vc '^none$' retrain.txt) jobs: $(awk '{print $2}' retrain_ranges.txt | tr '\n' ' '))"
    loop_start  # the loop ends itself after 30 idle minutes (retraining has no d140_cond.sh)
    stage_with_retry test
    loop_stop
    date -Iseconds > part1_done.txt
    log "finished test stages (frozen method)"
fi
# ---- part 2: W students and calibration, then rule E', TW, ET (d147_run.sh) ----
for c in $CONDS; do
    r=$D/c_$c
    mkdir -p "$r/checkpoints/students" "$r/fcal_w"
    for x in "$td"/d143/run/checkpoints/students/d143_ka_p?_7?; do [[ -e $r/checkpoints/students/$(basename "$x") ]] || cp -rl "$x" "$r/checkpoints/students/" 2> /dev/null || cp -r "$x" "$r/checkpoints/students/"; done
    (($(ls "$r"/checkpoints/students/d143_ka_p?_7?/params.pkl | wc -l) == 24)) || fail "c_$c W students"
    for x in "$td/d147/c_$c"/fcal_w/v*; do [[ -s $x/finished.txt && ! -e $r/fcal_w/$(basename "$x") ]] && cp -r "$x" "$r/fcal_w/"; done
    (($(ls -d "$r"/fcal_w/v*_0_*/finished.txt | wc -l) == 12 && $(ls -d "$r"/fcal_w/v*_n_*/finished.txt | wc -l) == 12)) || fail "c_$c W calibration copy"
done
if [[ ! -s $root/ready.txt ]]; then
    D147_DIR=$D D147_CONDS="$CONDS" D147_W0=347000 D147_SEED_BASE=$D140_SEED_BASE D147_OFF=$D140_OFF D147_ARMS=oracle D147_SKIP_REPRO=1 D147_REF=$td/d140 \
        bash scripts/d147_run.sh 8>&- >> driver_147.log 2>&1 || fail "rule E' / TW / ET (d147_run.sh): $(tail -1 driver_147.log)"
fi
log "rule E', TW, ET done: $(grep -E '^.{25} (stage [2-5]|ready)' driver_147.log | cut -c27-140 | tr '\n' '|')"
# ---- part 3: G (record) ----
if [[ ! -s finished_b.txt ]]; then
    D149_A=$D D149_CONDS="$CONDS" D149_SEED_BASE=$D140_SEED_BASE D149_OFF=$D140_OFF D149_W0=347000 D149_WNB=346600 D149_REF=/nonexistent \
        D149_TAG=_g D149_MODE=stageb D149_TW=0 bash scripts/d149_stage_a.sh 8>&- >> driver_g.log 2>&1 || fail "G (d149_stage_a.sh): $(tail -1 driver_g.log)"
fi
log "G done: $(grep '^VERDICT' report_b.txt)"
# ---- part 4: FS (record; only when the reference is v4) ----
if [[ $REF == FS && ! -s finished_fs_b.txt ]]; then
    D151_A=$D D151_CONDS="$CONDS" D151_SEED_BASE=$D140_SEED_BASE D151_OFF=$D140_OFF D151_W0=347000 D151_WNB=346600 D151_REF=/nonexistent \
        D151_TAG=_b D151_MODE=stageb bash scripts/d151_stage.sh 8>&- >> driver_fs.log 2>&1 || fail "FS (d151_stage.sh): $(tail -1 driver_fs.log)"
fi
[[ $REF == FS ]] && log "FS done: $(grep '^VERDICT' report_fs_b.txt)"
# ---- part 5: S (verdict) ----
if [[ ! -s finished_s_b.txt ]]; then
    D152_A=$D D152_CONDS="$CONDS" D152_SEED_BASE=$D140_SEED_BASE D152_OFF=$D140_OFF D152_REF=$REF D152_AREF=/nonexistent \
        D152_TAG=_b D152_MODE=stageb bash scripts/d152_stage.sh 8>&- >> driver_s.log 2>&1 || fail "S (d152_stage.sh): $(tail -1 driver_s.log)"
fi
cp report_s_b.txt report.txt
grep '^VERDICT' report_s_b.txt > verdict.txt
date -Iseconds > finished.txt
log "finished stage B: $(cat verdict.txt)"
