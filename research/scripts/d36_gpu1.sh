#!/usr/bin/env bash
# Each worker owns one GPU and runs both speeds sequentially inside the pilot directory.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
slot=$1
case "$slot" in
    0) alpha=1.0; label=100 ;;
    1) alpha=0.8; label=080 ;;
    2) alpha=0.6; label=060 ;;
    3) alpha=0.4; label=040 ;;
    *) exit 2 ;;
esac
export GPU="$slot" CACHE_DIR=/mnt/newssd/cjkim/isaac-cache
export SIMDIST_SECCOMP="$HOME/simdist-docker/seccomp-clone3.json"
for speed in 0.3 0.6; do
    dest="$root/cap${label}_s${speed/./}"
    if [[ -s "$dest/summary.json" ]]; then continue; fi
    if [[ -e "$dest" ]]; then dest="$dest.retry$(date +%s)"; fi
    printf 'START gpu=%s speed=%s directory=%s\n' "$slot" "$speed" "$dest"
    bash "$root/scripts/d36_go1.sh" collect "$dest" --alpha "$alpha" --speed "$speed" --seed 11 --active-seconds 150 > "$dest.console" 2>&1
    printf 'DONE gpu=%s speed=%s directory=%s\n' "$slot" "$speed" "$dest"
done
