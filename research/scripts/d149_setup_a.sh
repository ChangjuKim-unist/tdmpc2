#!/usr/bin/env bash
# Design 149 (registered) stage A setup (gpu1): condition roots td/d149/a/c_X = hard-link copies of the finished design-148 roots
# td/d148/c_X (root-owned docker outputs, which cannot be hard-linked, are plain copies) (X in D149_CONDS, default 0 n h1 h2 d1 d2; design 148 is only read: the stage writes new names only, and files it may
# append to -- failures.txt -- are replaced by private copies first), plus the new design-149 scripts in each root and a fresh copy of
# the repo scripts in td/d149/a/run. Checks that the scripts the stage uses are the repo versions.
# Usage (gpu1, in the repo): bash research/scripts/d149_setup_a.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
td=/mnt/newssd/cjkim/td; D=${D149_A:-$td/d149/a}
CONDS=${D149_CONDS:-0 n h1 h2 d1 d2}
USED="d140_lib.py d140_cell.py d141_cell.py d144_tw.py d147_sb.py d110_handover.py d112_trigger.py d90_lib.py d114_extract.py d129_restand_check.py
      d127_guard.py d140_check.py d54_slot_t.sh d107_log_job.sh d140_ev_job.sh d84e_ev_job.sh d142_alone_cmp.py"
mkdir -p "$D/run/scripts"
cp -r "$repo/research/scripts/." "$D/run/scripts/"
git -C "$repo" rev-parse HEAD > "$D/run/repo_commit.txt"
for X in $CONDS; do
    S=$td/d148/c_$X; R=$D/c_$X
    [[ -s $td/d148/run/finished.txt && -s $S/sb.json && -s $S/allline.json ]] || { echo "design 148 root $S not finished"; exit 1; }
    if [[ ! -d $R ]]; then
        cp -al "$S" "$R" 2> /dev/null || true  # files owned by root (docker outputs) cannot be hard-linked by us: copied next
        err=$(cp -an "$S/." "$R/" 2>&1 | grep -v "are the same file" || true)
        [[ -z $err ]] || { echo "c_$X: copy failed: $err"; exit 1; }
    fi
    [[ $(cd "$S" && find . | sort | md5sum) == $(cd "$R" && find . ! -path ./scripts/d149_gs.py | sort | md5sum) ]] || { echo "c_$X: tree differs from design 148"; exit 1; }
    for f in failures.txt; do
        if [[ -f $R/$f && $(stat -c %h "$R/$f") -gt 1 ]]; then cp "$R/$f" "$R/$f.copy" && mv "$R/$f.copy" "$R/$f"; fi
    done
    cp "$repo"/research/scripts/d149_gs.py "$R/scripts/"
    for s in $USED; do cmp -s "$repo/research/scripts/$s" "$R/scripts/$s" || { echo "c_$X: scripts/$s differs from the repo"; exit 1; }; done
    echo "c_$X: hard-link copy of design 148 ($(ls "$R/logs" | wc -l) logs, $(ls "$R/logs_w" | wc -l) W logs), scripts checked"
done
