#!/usr/bin/env bash
# Design 148 (registered) orchestrator (gpu1 td/d148/run, after D147_DIR=td/d148 D147_CONDS="0 n h1 h2 d1 d2" d147_setup.sh): the v2
# development failure map. The design-147 pipeline (d147_run.sh: W calibration, rule E', TW, ET, alone audit; stage 0 reuses the
# design-147 reproduction check of the same design-140 outputs) on the six dev condition roots, W calibration bases 348000 (letter 0)
# and 348100 + 100 i (letter n; dev 0 walks it under the nuisance of n, as design 140 did); then d148_devmap.py allline per condition and
# d148_devmap.py report -> report.txt. No criteria. Usage (in td/d148/run): bash scripts/d148_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
td=/mnt/newssd/cjkim/td
export D147_DIR=$td/d148 D147_CONDS="0 n h1 h2 d1 d2" D147_W0=348000 D147_WNBASE=348100 D147_REPRO=$td/d147/run/repro/compare.txt
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
log "d148 starting (repo $(cat repo_commit.txt), conditions $D147_CONDS; the pipeline lines below are d147_run.sh's)"
[[ -s ready.txt ]] || bash scripts/d147_run.sh || fail "pipeline (d147_run.sh)"
for X in $D147_CONDS; do
    (cd "$td/d148/c_$X" && docker run --rm --user "$(id -u):$(id -g)" -e D132_VOTE=3 -e D130_DROP06=/run/drop06.txt -e D136_ALL_ENS=1 -v "$PWD:/run" -w /run \
        simdist:latest python scripts/d148_devmap.py allline "$X" > allline.txt 2>&1) || fail "ALL line $X: $(tail -2 "$td/d148/c_$X/allline.txt")"
done
log "ALL line done: $(cat "$td"/d148/c_*/allline.txt | grep -c '^ALL line') conditions"
docker run --rm -e "D148_CONDS=$D147_CONDS" -v "$td/d148:/r" -w /r/run simdist:latest python scripts/d148_devmap.py report /r > report.txt 2>&1 || fail "report"
date -Iseconds > finished.txt
log "finished report"
