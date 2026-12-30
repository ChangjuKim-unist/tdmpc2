#!/usr/bin/env bash
# Design 143 (local RTX 3060; gpu1 and gpu4 are off-limits since the 2026-12-30 server-room shutdown): build RUN/scripts from the
# repository scripts at the current commit and rewrite only host-specific lines (as d98_local_setup.sh did):
#   /mnt/newssd/cjkim -> /home/rml/td_local/newssd (local mirror of the gpu1 folders the pipeline reads),
#   $HOME/simdist-docker/seccomp-clone3.json -> /home/rml/td_local/mnt/seccomp-clone3.json (same file, copied from gpu1),
#   the "GPU is free" thresholds of the training stages (d67_stage.sh, d93_job.sh, d105_stage.sh, d105_job.sh) 350 -> 1200 MiB, since
#   the local display uses about 400-500 MiB.
# Writes RUN/local_changes.txt (files whose content changed) and RUN/still_gpu1_paths.txt. Usage: d143_local_setup.sh RUN
set -euo pipefail
run=$1
repo=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$run/scripts"
cp -a "$repo/." "$run/scripts/"
git -C "$repo" rev-parse HEAD > "$run/repo_commit.txt"
cd "$run/scripts"
: > ../local_changes.txt
for f in *.sh *.py; do
    before=$(sha256sum "$f" | cut -d' ' -f1)
    sed -i -e 's#/mnt/newssd/cjkim#/home/rml/td_local/newssd#g' \
           -e 's#\$HOME/simdist-docker/seccomp-clone3.json#/home/rml/td_local/mnt/seccomp-clone3.json#g' "$f"
    case $f in
        d67_stage.sh|d93_job.sh|d105_stage.sh|d105_job.sh)
            sed -i -e 's/--format=csv,noheader,nounits) -gt 350 \]\]/--format=csv,noheader,nounits) -gt 1200 ]]/' "$f";;
    esac
    [[ $(sha256sum "$f" | cut -d' ' -f1) == "$before" ]] || echo "$f" >> ../local_changes.txt
done
grep -l "/mnt/newssd" *.sh *.py > ../still_gpu1_paths.txt || true
for f in d67_stage.sh d93_job.sh d105_stage.sh d105_job.sh; do grep -q -- "-gt 1200 ]]" "$f" || { echo "threshold not rewritten in $f" >&2; exit 1; }; done
echo "changed $(wc -l < ../local_changes.txt) files; still mentioning /mnt/newssd: $(wc -l < ../still_gpu1_paths.txt)"
