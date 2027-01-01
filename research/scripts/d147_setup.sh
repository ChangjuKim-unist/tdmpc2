#!/usr/bin/env bash
# Design 147 (registered): scoreboard condition roots on gpu1. For each test condition NAME, td/d147/c_NAME is a copy of td/d140/c_NAME
# (top-level files and the folders logs, eval, calib, fcal, lcal, routed copied; checkpoints hard-linked, they are only read), with
# scripts = the repository's research/scripts at the current commit (repo_commit.txt) and the W students d143_ka_p1..p4 units 71-76
# (td/d143/run/checkpoints/students, copied from the local machine 2027-01-01, md5 checked) added. The design-140 folders are only read.
# Also td/d147/run (driver folder, scripts copy). Design 148: D147_DIR = design folder (default td/d147), D147_CONDS = condition names.
# Usage (gpu1 host): d147_setup.sh
set -euo pipefail
td=/mnt/newssd/cjkim/td
here=$(cd "$(dirname "$0")" && pwd)
DD=${D147_DIR:-$td/d147}  # design 148
mkdir -p "$DD/run"
[[ -d $DD/run/scripts ]] || cp -r "$here" "$DD/run/scripts"
git -C "$here" rev-parse HEAD > "$DD/run/repo_commit.txt"
for c in ${D147_CONDS:-t1 t2 t3 t4 h3}; do
    s=$td/d140/c_$c; r=$DD/c_$c
    [[ -s $s/test_done.txt ]] || { echo "design 140 c_$c has no test_done.txt"; exit 1; }
    if [[ -s $r/setup_done.txt ]]; then echo "c_$c ready"; continue; fi
    mkdir -p "$r"
    find "$s" -maxdepth 1 -type f ! -name '*.lock' -exec cp -p {} "$r/" \;
    for d in logs eval calib fcal lcal routed; do [[ -d $s/$d && ! -e $r/$d ]] && cp -r "$s/$d" "$r/$d"; done
    [[ -e $r/checkpoints ]] || cp -rl "$s/checkpoints" "$r/checkpoints"
    [[ -e $r/scripts ]] || cp -r "$here" "$r/scripts"
    cp "$DD/run/repo_commit.txt" "$r/"
    for x in "$td"/d143/run/checkpoints/students/d143_ka_p?_7?; do
        [[ -e $r/checkpoints/students/$(basename "$x") ]] || cp -rl "$x" "$r/checkpoints/students/"
    done
    n=$(ls "$r"/checkpoints/students/d143_ka_p?_7?/params.pkl | wc -l)
    ((n == 24)) || { echo "c_$c: $n of 24 W students"; exit 1; }
    for d in logs eval; do
        a=$(find "$s/$d" -name finished.txt | wc -l); b=$(find "$r/$d" -name finished.txt | wc -l)
        ((a == b)) || { echo "c_$c: $d copy $b of $a finished"; exit 1; }
    done
    date -Iseconds > "$r/setup_done.txt"
    echo "c_$c: copied from design 140 ($(ls "$r/logs" | wc -l) logs, $(find "$r/eval" -name planner_eval.json | wc -l) evaluations), 24 W students"
done
