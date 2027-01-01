#!/usr/bin/env bash
# Design 142 (and later designs run two jobs per GPU): alone-rerun audit, an infrastructure check against silent corruption (not a
# criterion). After the run and before the verdict, a fixed-rng sample of finished session-log jobs (default 4 jobs = 8 slots) and of
# finished student-ensemble evaluations (default 8; teacher evaluations always ran alone) is run again with the same job lines and seeds,
# one job per GPU (default d54_slot_t.sh rule: only on an empty GPU), into scratch roots RUN/alone_audit/c_NAME (scripts copied, students
# hard-linked; the design's outputs are only read). d142_alone_cmp.py compares arrays (logs) and rows/quality (evaluations).
# It also counts PhysX GPU errors: errored slot runs / all slot runs (current, renamed *.physx*, *.incomplete*) and errored evaluation
# runs / all evaluation runs (run*.log), and the reruns (physx_retry.txt resubmissions and renames, failures.txt attempts).
# Writes RUN/alone_audit/{sample.txt, compare.txt, physx.txt}; exit 1 on any mismatch.
# Design 147 options (unset = design 142): D142_CMP_DIR = folder of d142_alone_cmp.py (default DESIGN_DIR/run/scripts); D142_TOL = the
# evaluation tolerance of d142_alone_cmp.py (passed to it).
# Usage (gpu1 host, in the design run dir): d142_alone_audit.sh DESIGN_DIR OFF [NLOGJOBS NEVALS RNGSEED]
set -uo pipefail
D=$1; OFF=$2; NL=${3:-4}; NE=${4:-8}; SEED=${5:-142}
td=/mnt/newssd/cjkim/td; A=${D142_AUDIT_DIR:-$D/run/alone_audit}  # scratch override for tests
mkdir -p "$A"
PAT='fail to launch|Cuda context manager error'
# ---- PhysX error counts ----
{
    sl=$(ls -d "$D"/c_*/logs/*/s0[0-9] "$D"/c_*/logs/*/s0[0-9].* 2> /dev/null | wc -l)
    se=$(for s in "$D"/c_*/logs/*/s0[0-9] "$D"/c_*/logs/*/s0[0-9].*; do [[ -f $s/run.log ]] && grep -lE "$PAT" "$s/run.log"; done 2> /dev/null | wc -l)
    el=$(ls "$D"/c_*/eval/*/*/*_s"$OFF"*/run*.log 2> /dev/null | wc -l)
    ee=$(ls "$D"/c_*/eval/*/*/*_s"$OFF"*/run*.log 2> /dev/null | xargs -r grep -lE "$PAT" | wc -l)
    echo "PHYSX log slot runs with the error: $se of $sl"
    echo "PHYSX evaluation runs with the error: $ee of $el"
    echo "PHYSX renamed outputs $(cat "$D/run/physx_retry.txt" 2> /dev/null | grep -c -- '->'), resubmitted jobs $(cat "$D/run/physx_retry.txt" 2> /dev/null | grep -c resubmitted), scheduler attempt failures (any cause) $(cat "$D"/c_*/failures.txt 2> /dev/null | grep -c FAILED)"
} > "$A/physx.txt"
# ---- sample ----
python3 - "$D" "$OFF" "$NL" "$NE" "$SEED" > "$A/sample.txt" <<'EOF' || { echo "sampling failed"; exit 1; }
import glob, os, random, sys
D, off, nl, ne, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
logs, evs = set(), set()
for c in sorted(glob.glob(D + "/c_*")):
    name = os.path.basename(c)[2:]
    for f in ("logs_phase1.txt", "logs_phase2.txt"):
        for l in open(os.path.join(c, f)) if os.path.exists(os.path.join(c, f)) else []:
            w = l.split()
            if len(w) > 1 and w[0].endswith("d107_log_job.sh") and os.path.isfile("%s/logs/%s/finished.txt" % (c, w[1])):
                logs.add((name, " ".join(w)))
    for f in sorted(glob.glob(c + "/evals_*.txt")):
        for l in open(f):
            w = l.split()
            if len(w) == 9 and w[0].endswith("d140_ev_job.sh") and w[1] == "s" and w[8] == off:
                e = "%s/eval/%s/%s/%s_%s_s%s" % (c, w[5], w[7], w[2], w[4], w[8])
                if os.path.isfile(e + "/finished.txt") and os.path.isfile(e + "/planner_eval.json"):
                    evs.add((name, " ".join(w)))
rng = random.Random(seed)
for name, line in rng.sample(sorted(logs), min(nl, len(logs))):
    print("log", name, line)
for name, line in rng.sample(sorted(evs), min(ne, len(evs))):
    print("eval", name, line)
print("# drawn with random.Random(%d) from %d finished log jobs and %d finished student evaluations" % (seed, len(logs), len(evs)))
EOF
# ---- scratch roots and alone reruns (default scheduling: one job per GPU, empty GPU only) ----
cmds=()
while read -r kind name line; do
    [[ $kind == \#* ]] && continue
    c=$D/c_$name; r=$A/c_$name
    if [[ ! -d $r/scripts ]]; then
        mkdir -p "$r/logs" "$r/eval" "$r/checkpoints"
        cp -r "$c/scripts" "$r/"
        cp -rl "$c/checkpoints/students" "$r/checkpoints/" 2> /dev/null || cp -r "$c/checkpoints/students" "$r/checkpoints/"
    fi
    read -r _ _ _ _ nui <<< "$(cd "$c" && python3 scripts/d140_lib.py cond "$name")"
    [[ $nui == - ]] && nui=
    env=(env -u D54_PER_GPU D54_LOCKDIR=$td/d107/run D134_NUI_N="$nui" D140_NUI="$nui" SPEEDS="0.9 1.2")
    [[ $kind == log ]] && env+=(D129_RESTAND=1)
    cmds+=("cd $r && ${env[*]@Q} bash scripts/d54_slot_t.sh $line")
done < "$A/sample.txt"
printf '%s\n' "${cmds[@]}" > "$A/commands.txt"
[[ ${D142_AUDIT_DRY:-} == 1 ]] && { echo "dry run: $(grep -vc '^#' "$A/sample.txt") sampled"; exit 0; }
printf '%s\n' "${cmds[@]}" | xargs -r -d '\n' -P 4 -I{} bash -c {} > "$A/rerun.log" 2>&1
# ---- compare ----
args=()
while read -r kind name line; do
    [[ $kind == \#* ]] && continue
    set -- $line
    if [[ $kind == log ]]; then args+=(log "/d/c_$name/logs/$2" "/a/c_$name/logs/$2")
    else args+=(eval "/d/c_$name/eval/$6/$8/$3_$5_s$9" "/a/c_$name/eval/$6/$8/$3_$5_s$9"); fi
done < "$A/sample.txt"
docker run --rm -e "D142_TOL=${D142_TOL:-}" -v "$D:/d:ro" -v "$A:/a:ro" -v "${D142_CMP_DIR:-$D/run/scripts}:/s:ro" simdist:latest python /s/d142_alone_cmp.py "${args[@]}" > "$A/compare.txt" 2>&1
st=$?
tail -1 "$A/compare.txt"
exit $st
