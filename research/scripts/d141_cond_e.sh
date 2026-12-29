#!/usr/bin/env bash
# Design 141 (registered): rule-E stage of one condition root (after d140_cond.sh test): d141_early.py (rule E on the session's logs,
# check against the frozen read size), the evaluations rule E's routes need (same units and offset; finished ones skipped), G
# composition (d127_guard) where rule E routes to G and the frozen method did not, the evaluation check, d141_cell.py -> cells_e.json.
# Usage: d141_cond_e.sh NAME (environment as the d141_run.sh / d142_run.sh driver: D140_SEED_BASE, D140_OFF, D140_ARMS; design 142 adds
# D142_CONSEC, D142_J)
set -uo pipefail
NAME=$1
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver_e.lock; flock -n 9 || { echo "driver e already running"; exit 1; }
export D54_LOCKDIR=/mnt/newssd/cjkim/td/d107/run
read -r I C SET CALSRC NUI <<< "$(python3 scripts/d140_lib.py cond "$NAME")"
[[ $NUI == - ]] && NUI=
export D134_NUI_N=$NUI D140_NUI=$NUI
OFF=${D140_OFF:?}; RP=0.721348
[[ -s test_done.txt ]] || { echo "test stage not done"; exit 1; }
log() { echo "$(date -Iseconds) $NAME: $*"; }
done_job() { [[ $(basename "$1") == d140_ev_job.sh && -s eval/$6/$8/$3_$5_s$9/finished.txt && -s eval/$6/$8/$3_$5_s$9/planner_eval.json ]]; }
slot() { for x in "$@"; do done_job $x || echo "$x"; done | xargs -r -P 4 -L 1 bash scripts/d54_slot_t.sh; }
dk() { docker run --rm --user "$(id -u):$(id -g)" -e D132_VOTE=3 -e D130_DROP06=/run/drop06.txt -e "D140_SEED_BASE=${D140_SEED_BASE:-}" \
    -e "D140_ARMS=${D140_ARMS:-nominal broad oracle}" -e "D142_CONSEC=${D142_CONSEC:-}" -e "D142_J=${D142_J:-}" -v "$root:/run" -w /run simdist:latest "$@"; }
dk python scripts/d141_early.py "$NAME" $OFF > early.txt 2>&1 || { echo "rule E failed"; tail -5 early.txt; exit 1; }
mapfile -t EJ < evals_early.txt
if ((${#EJ[@]})); then slot "${EJ[@]}"; fi
n=$(for x in "${EJ[@]:-}"; do [[ -n $x ]] && { set -- $x; echo "eval/$6/$8/$3_$5_s$9/finished.txt"; }; done | xargs -r ls 2>/dev/null | wc -l)
((n == ${#EJ[@]})) || { echo "missing rule-E evaluations ($n of ${#EJ[@]})"; exit 1; }
python3 - <<'EOF' > guard_cells_e.txt
import json
fz = json.load(open("method_routes.json", encoding="utf-8"))
for cell, e in json.load(open("early.json")).items():
    if e["applies"] and e["route"] == "guard" and fz[cell]["route"] != "guard":
        print(cell, e["cap"])
EOF
while read -r cell cap; do
    docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=$RP" -e D96_CONDS=$C -e "D127_UNITS=0 1" -v "$root:/run" -w /run/scripts simdist:latest \
        python d127_guard.py /run "$cell-d128_g_ens" $OFF /run "$cell-d95_k028_ens" /run "$cell-d122_t030_ens" "$cap" >> guard_e.txt 2>&1 || { echo "guard failed $cell"; exit 1; }
done < guard_cells_e.txt
python3 scripts/d140_check.py evals "$NAME" $OFF > check_evals_e.txt || { cat check_evals_e.txt; exit 1; }
dk python scripts/d141_cell.py "$NAME" $OFF > cell_e.txt 2>&1 || { echo "rule-E cell report failed"; tail -5 cell_e.txt; exit 1; }
log "rule E: $(tail -1 early.txt); $(cat check_evals_e.txt)"
date -Iseconds > e_done.txt
