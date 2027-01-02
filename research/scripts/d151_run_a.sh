#!/usr/bin/env bash
# Design 151 (registered) stage A driver (gpu1 td/d151/a/run, after d151_setup_a.sh): d151_stage.sh with its stage-A defaults (dev
# conditions 0 n h1 h2 d1 d2, W calibration of design 148 348000 / 348100, evaluation offset 140000, audit reference td/d149/a,
# report_fs_a.txt), then the folder check: files under td/d149/a and td/d148 modified after run/setup_start.txt (must be 0) -> integrity.txt.
# Usage (in td/d151/a/run): bash scripts/d151_run_a.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 8>driver_a151.lock; flock -n 8 || { echo "design-151 stage-A driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td
[[ $root == "$td/d151/a/run" ]] || { echo "run in $td/d151/a/run"; exit 1; }
log() { echo "$(date -Iseconds) $*"; }
fail() { echo "$(date -Iseconds) FAILED: $*"; exit 1; }
[[ -s setup_done.txt ]] || fail "setup not done (d151_setup_a.sh)"
log "design 151 stage A starting (repo $(cat repo_commit.txt))"
if [[ ! -s finished_fs_a.txt ]]; then
    bash scripts/d151_stage.sh 8>&- >> driver_fs.log 2>&1 || fail "FS stage: $(tail -2 driver_fs.log)"
fi
echo "files under td/d149/a and td/d148 modified after setup start: $(find "$td/d149/a" "$td/d148" -newer setup_start.txt -type f | wc -l)" > integrity.txt
grep -q "setup start: 0$" integrity.txt || fail "integrity: $(cat integrity.txt)"
log "finished stage A: $(grep '^VERDICT' report_fs_a.txt) · $(cat integrity.txt)"
