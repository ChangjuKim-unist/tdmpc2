#!/usr/bin/env bash
# Design 150 (registered) driver (gpu1 td/d150/run, after d150_setup.sh): scoreboard 2 = method v3 on the design-140 test set.
#   1 G on the design-147 roots with the design-149 code: d149_stage_a.sh with D149_A=td/d150, conditions t1 t2 t3 t4 h3, the W
#     calibration of design 147 (bases 347000 / 347200-347600 -> D149_W0 347000, D149_WNB 346600), seed base and evaluation offset of
#     design 140 (140000), audit reference td/d147 (its evaluations are not new), report mode stageb with D149_TW=0 (report_b.txt: E / ET
#     / G tables and the design-149 B criteria, reference only here).
#   2 d150_sb.py report -> report.txt (arms F, E, G; checks S1-S3 of G against F).
#   3 integrity: files under td/d147 modified after run/setup_start.txt (must be 0) and the committed design-147 result files
#     (research/results/d147_scoreboard1, .json/.txt with the same name in td/d147) byte-equal to td/d147 -> integrity.txt.
# Usage (in td/d150/run): bash scripts/d150_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 8>driver_150.lock; flock -n 8 || { echo "design-150 driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td; D=$td/d150; CONDS="t1 t2 t3 t4 h3"
[[ $root == "$D/run" ]] || { echo "run in $D/run"; exit 1; }
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
[[ -s setup_done.txt ]] || fail "setup not done (d150_setup.sh)"
log "design 150 starting (repo $(cat repo_commit.txt))"
if [[ ! -s finished_b.txt ]]; then
    D149_A=$D D149_CONDS="$CONDS" D149_W0=347000 D149_WNB=346600 D149_REF=$td/d147 D149_TAG=_g D149_MODE=stageb D149_TW=0 \
        bash scripts/d149_stage_a.sh 8>&- >> driver_g.log 2>&1 || fail "G stage: $(tail -2 driver_g.log)"
fi
log "G stage done: $(grep -h '^G done\|^W logs done\|alone audit' driver_g.log | tail -3 | cut -c1-300 | tr '\n' '|')"
docker run --rm -e "D150_CONDS=$CONDS" -v "$D:/r" -w /r/run simdist:latest python scripts/d150_sb.py report /r > report.txt 2>&1 || fail "report: $(tail -3 report.txt)"
{
    echo "files under td/d147 modified after setup start: $(find "$td/d147" -newer setup_start.txt -type f | wc -l)"
    n=0; bad=0
    for f in ~/tdmpc2/research/results/d147_scoreboard1/{c_*,run}/*; do
        [[ $f == *.json || $f == *.txt ]] || continue
        g=$td/d147/${f#*/d147_scoreboard1/}
        [[ -f $g ]] || continue
        n=$((n + 1)); cmp -s "$f" "$g" || { bad=$((bad + 1)); echo "differs: $g"; }
    done
    echo "committed design-147 result files equal to td/d147: $((n - bad)) of $n"
} > integrity.txt
grep -q "modified after setup start: 0$" integrity.txt && ! grep -q "^differs" integrity.txt || fail "integrity: $(tr '\n' ' ' < integrity.txt)"
date -Iseconds > finished.txt
log "finished: $(grep '^SCOREBOARD' report.txt) · $(tr '\n' ' ' < integrity.txt)"
