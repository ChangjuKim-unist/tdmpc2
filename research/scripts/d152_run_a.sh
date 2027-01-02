#!/usr/bin/env bash
# Design 152 (registered) stage A driver (gpu1 td/d152/a/run, after d152_setup_a.sh): d152_stage.sh with its stage-A defaults (dev
# conditions 0 n h1 h2 d1 d2, evaluation offset 140000, audit reference td/d151/a, report_s_a.txt) and the reference of the registration
# (D152_REF = G if design 151 failed, FS if it passed: read from td/d151/run/verdict.txt), then the folder check: files under td/d151/a,
# td/d149/a and td/d148 modified after run/setup_start.txt (must be 0) -> integrity.txt.
# Usage (in td/d152/a/run): bash scripts/d152_run_a.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 8>driver_a152.lock; flock -n 8 || { echo "design-152 stage-A driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td
[[ $root == "$td/d152/a/run" ]] || { echo "run in $td/d152/a/run"; exit 1; }
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
[[ -s setup_done.txt ]] || fail "setup not done (d152_setup_a.sh)"
[[ -s $td/d151/run/verdict.txt ]] || fail "design 151 stage B has no verdict"
if grep -q -- "-> PASS" "$td/d151/run/verdict.txt"; then REF=FS; else REF=G; fi
echo "$REF" > ref.txt
log "design 152 stage A starting (repo $(cat repo_commit.txt), reference $REF from design 151: $(cat "$td/d151/run/verdict.txt"))"
if [[ ! -s finished_s_a.txt ]]; then
    D152_REF=$REF bash scripts/d152_stage.sh 8>&- >> driver_s.log 2>&1 || fail "S stage: $(tail -2 driver_s.log)"
fi
echo "files under td/d151/a, td/d149/a and td/d148 modified after setup start: $(find "$td/d151/a" "$td/d149/a" "$td/d148" -newer setup_start.txt -type f | wc -l)" > integrity.txt
grep -q "setup start: 0$" integrity.txt || fail "integrity: $(cat integrity.txt)"
log "finished stage A: $(grep '^VERDICT' report_s_a.txt) · $(cat integrity.txt)"
