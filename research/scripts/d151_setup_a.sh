#!/usr/bin/env bash
# Design 151 (registered) stage A setup (gpu1): condition roots td/d151/a/c_X = hard-link copies of the design-149 stage A roots
# td/d149/a/c_X (X = 0 n h1 h2 d1 d2: design-148 dev sessions with G done; root-owned files are plain copies). Design 149 (and 148) only read:
#   - run/setup_start.txt is written first (d151_run_a.sh later counts files under td/d149/a and td/d148 modified after it; must be 0);
#   - the copy's file tree must equal design 149's;
#   - every hard link the G stage could write through is broken by copy-then-mv (new inode, same bytes): top-level files, all files
#     under eval/ (lock files are opened for writing; d127_guard writes composite planner_eval.json in place), and scripts/;
#   - the repo versions of d149_gs.py (design-151 options, default unchanged) and d147_sb.py are put in by copy-then-mv, and the
#     scripts the stage uses must equal the repo versions.
# Also a fresh copy of the repo scripts in td/d151/a/run. Usage (gpu1, in the repo): bash research/scripts/d151_setup_a.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
td=/mnt/newssd/cjkim/td; D=$td/d151/a; SRC=$td/d149/a
CONDS="0 n h1 h2 d1 d2"
USED="d140_lib.py d140_cell.py d141_cell.py d144_tw.py d147_sb.py d149_gs.py d110_handover.py d112_trigger.py d90_lib.py d114_extract.py
      d129_restand_check.py d127_guard.py d140_check.py d54_slot_t.sh d107_log_job.sh d140_ev_job.sh d84e_ev_job.sh d142_alone_cmp.py"
[[ -s $SRC/run/finished_a.txt && -s $SRC/run/report_a.txt ]] || { echo "design 149 stage A not finished"; exit 1; }
mkdir -p "$D/run/scripts"
[[ -s $D/run/setup_start.txt ]] || date -Iseconds > "$D/run/setup_start.txt"
cp -r "$repo/research/scripts/." "$D/run/scripts/"
git -C "$repo" rev-parse HEAD > "$D/run/repo_commit.txt"
cow() { local f; while IFS= read -r -d '' f; do cp -p "$f" "$f.cow" && mv "$f.cow" "$f"; done; }
for X in $CONDS; do
    S=$SRC/c_$X; R=$D/c_$X
    [[ -s $S/sb.json && -s $S/gs.json && -s $S/gs_trig.json && -s $S/gs_w_done.txt && -d $S/fcal_w ]] || { echo "design 149 root $S not finished"; exit 1; }
    if [[ ! -d $R ]]; then
        cp -al "$S" "$R" 2> /dev/null || true  # files owned by root (docker outputs) cannot be hard-linked by us: copied next
        err=$(cp -an "$S/." "$R/" 2>&1 | grep -v "are the same file" || true)
        [[ -z $err ]] || { echo "c_$X: copy failed: $err"; exit 1; }
    fi
    [[ $(cd "$S" && find . | sort | md5sum) == $(cd "$R" && find . | sort | md5sum) ]] || { echo "c_$X: tree differs from design 149"; exit 1; }
    find "$R" -maxdepth 1 -type f -links +1 -print0 | cow
    find "$R/eval" "$R/scripts" -type f -links +1 -print0 | cow
    for s in d149_gs.py d147_sb.py; do cp "$repo/research/scripts/$s" "$R/scripts/$s.new" && mv "$R/scripts/$s.new" "$R/scripts/$s"; done
    for s in $USED; do cmp -s "$repo/research/scripts/$s" "$R/scripts/$s" || { echo "c_$X: scripts/$s differs from the repo"; exit 1; }; done
    n=$( { find "$R" -maxdepth 1 -type f -links +1; find "$R/eval" "$R/scripts" -type f -links +1; } | wc -l)
    ((n == 0)) || { echo "c_$X: $n writable files still hard-linked"; exit 1; }
    echo "c_$X: hard-link copy of design 149 stage A ($(ls "$R/logs" | wc -l) logs, $(ls "$R/logs_w" | wc -l) TW W logs, $(ls "$R/logs_w1" 2> /dev/null | wc -l) G W logs), links of top-level, eval and script files broken, scripts checked"
done
date -Iseconds > "$D/run/setup_done.txt"
