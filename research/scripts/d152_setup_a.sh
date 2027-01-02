#!/usr/bin/env bash
# Design 152 (registered) stage A setup (gpu1): condition roots td/d152/a/c_X = hard-link copies of the design-151 stage A roots
# td/d151/a/c_X (X = 0 n h1 h2 d1 d2: design-148 dev sessions with G and FS done; root-owned files are plain copies). Design 151 (and
# 149, 148) only read:
#   - run/setup_start.txt is written first (d152_run_a.sh later counts files under td/d151/a, td/d149/a and td/d148 modified after it;
#     must be 0);
#   - the copy's file tree must equal design 151's;
#   - every hard link the S stage could write through is broken by copy-then-mv (new inode, same bytes): top-level files, all files
#     under eval/ (lock files are opened for writing; d127_guard writes composite planner_eval.json in place), and scripts/;
#   - the repo version of d152_s.py is put in (new file), and the scripts the stage uses must equal the repo versions.
# Also a fresh copy of the repo scripts in td/d152/a/run. Usage (gpu1, in the repo): bash research/scripts/d152_setup_a.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
td=/mnt/newssd/cjkim/td; D=$td/d152/a; SRC=$td/d151/a
CONDS="0 n h1 h2 d1 d2"
USED="d140_lib.py d140_cell.py d141_cell.py d144_tw.py d147_sb.py d152_s.py d110_handover.py d90_lib.py d114_extract.py
      d129_restand_check.py d127_guard.py d140_check.py d54_slot_t.sh d107_log_job.sh d140_ev_job.sh d84e_ev_job.sh d142_alone_cmp.py"
[[ -s $SRC/run/finished_fs_a.txt && -s $SRC/run/report_fs_a.txt ]] || { echo "design 151 stage A not finished"; exit 1; }
mkdir -p "$D/run/scripts"
[[ -s $D/run/setup_start.txt ]] || date -Iseconds > "$D/run/setup_start.txt"
cp -r "$repo/research/scripts/." "$D/run/scripts/"
git -C "$repo" rev-parse HEAD > "$D/run/repo_commit.txt"
cow() { local f; while IFS= read -r -d '' f; do cp -p "$f" "$f.cow" && mv "$f.cow" "$f"; done; }
for X in $CONDS; do
    S=$SRC/c_$X; R=$D/c_$X
    [[ -s $S/sb.json && -s $S/gs.json && -s $S/gs_trig.json && -s $S/fs.json && -s $S/fs_trig.json && -s $S/fs_w_done.txt ]] || { echo "design 151 root $S not finished"; exit 1; }
    if [[ ! -d $R ]]; then
        cp -al "$S" "$R" 2> /dev/null || true  # files owned by root (docker outputs) cannot be hard-linked by us: copied next
        err=$(cp -an "$S/." "$R/" 2>&1 | grep -v "are the same file" || true)
        [[ -z $err ]] || { echo "c_$X: copy failed: $err"; exit 1; }
    fi
    [[ $(cd "$S" && find . | sort | md5sum) == $(cd "$R" && find . | sort | md5sum) ]] || { echo "c_$X: tree differs from design 151"; exit 1; }
    find "$R" -maxdepth 1 -type f -links +1 -print0 | cow
    find "$R/eval" "$R/scripts" -type f -links +1 -print0 | cow
    [[ -e $R/scripts/d152_s.py ]] || cp "$repo/research/scripts/d152_s.py" "$R/scripts/d152_s.py"
    for s in $USED; do cmp -s "$repo/research/scripts/$s" "$R/scripts/$s" || { echo "c_$X: scripts/$s differs from the repo"; exit 1; }; done
    n=$( { find "$R" -maxdepth 1 -type f -links +1; find "$R/eval" "$R/scripts" -type f -links +1; } | wc -l)
    ((n == 0)) || { echo "c_$X: $n writable files still hard-linked"; exit 1; }
    echo "c_$X: hard-link copy of design 151 stage A ($(ls "$R/logs" | wc -l) logs), links of top-level, eval and script files broken, scripts checked"
done
date -Iseconds > "$D/run/setup_done.txt"
