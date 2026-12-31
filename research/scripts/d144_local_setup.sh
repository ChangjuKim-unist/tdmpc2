#!/usr/bin/env bash
# Design 144 (local RTX 3060): build RUN/c_0 and RUN/c_n, two design-140-form condition roots, each with the repository scripts at the
# current commit rewritten for this machine (d143_local_setup.sh) and the walkers' students: R = d95_k028_p1..p4 (local mirror of
# gpu1 td/d95) and W = d143_ka_p1..p4 (trained locally in design 143), units 71-76 (48 params.pkl per root).
# Design 145: D144_ROOTS = condition names of the roots (default "0 n"; RUN/c_NAME).
# Usage: d144_local_setup.sh RUN
set -euo pipefail
run=$1
here=$(cd "$(dirname "$0")" && pwd)
RSRC=/home/rml/td_local/newssd/td/d95/run/checkpoints/students
WSRC=/home/rml/td_local/d143/run/checkpoints/students
for c in ${D144_ROOTS:-0 n}; do  # design 145
    root=$run/c_$c
    bash "$here/d143_local_setup.sh" "$root"
    mkdir -p "$root/checkpoints/students"
    for p in 1 2 3 4; do
        for u in 71 72 73 74 75 76; do
            for src in "$RSRC/d95_k028_p${p}_$u" "$WSRC/d143_ka_p${p}_$u"; do
                dst=$root/checkpoints/students/$(basename "$src")
                [[ -s $dst/params.pkl ]] || cp -r "$src" "$dst"
            done
        done
    done
    n=$(ls "$root"/checkpoints/students/{d95_k028,d143_ka}_p?_7?/params.pkl | wc -l)
    ((n == 48)) || { echo "c_$c: $n of 48 params.pkl" >&2; exit 1; }
    echo "c_$c: 48 students"
done
