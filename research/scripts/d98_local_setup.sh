#!/usr/bin/env bash
# Design 98 (local RTX 3060): build /home/rml/td_local/d98/run/scripts from the scripts that ran design 97 on gpu1 (copied to
# /home/rml/td_local/d97/run/scripts) plus the design-98 local files, and rewrite only host-specific lines:
#   /mnt/newssd/cjkim -> /home/rml/td_local/newssd (mirror of the gpu1 folders the pipeline reads),
#   $HOME/simdist-docker/seccomp-clone3.json -> /home/rml/td_local/mnt/seccomp-clone3.json (same file, copied from gpu1),
#   the "GPU is free" threshold in d67_stage.sh and d93_job.sh 350 -> 1200 MiB (the local display uses about 500 MiB).
# Writes local_changes.txt (files whose content changed). Usage: d98_local_setup.sh
set -euo pipefail
L=/home/rml/td_local
run=$L/d98/run
repo=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$run/scripts"
cp -a "$L/d97/run/scripts/." "$run/scripts/"
cp "$repo/d98_local_run.sh" "$repo/d54_slot_local.sh" "$repo/d98_run.sh" "$run/scripts/"
cd "$run/scripts"
: > ../local_changes.txt
for f in *.sh *.py; do
    before=$(sha256sum "$f" | cut -d' ' -f1)
    sed -i -e 's#/mnt/newssd/cjkim#/home/rml/td_local/newssd#g' \
           -e 's#\$HOME/simdist-docker/seccomp-clone3.json#/home/rml/td_local/mnt/seccomp-clone3.json#g' "$f"
    if [[ $f == d67_stage.sh || $f == d93_job.sh ]]; then sed -i -e 's/--format=csv,noheader,nounits) -gt 350 \]\]/--format=csv,noheader,nounits) -gt 1200 ]]/' "$f"; fi
    [[ $(sha256sum "$f" | cut -d' ' -f1) == "$before" ]] || echo "$f" >> ../local_changes.txt
done
grep -l "/mnt/newssd" *.sh *.py > ../still_gpu1_paths.txt || true
echo "changed $(wc -l < ../local_changes.txt) files; still mentioning /mnt/newssd: $(wc -l < ../still_gpu1_paths.txt)"
