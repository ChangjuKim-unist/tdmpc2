#!/usr/bin/env bash
# Design 112: one switch log (d112_switch_log.py): the student ensemble MEMBERS (unit SEED % 6) walks until a fixed control tick, then
# the per-leg teacher TEACHER_DR (policy iteration D106_ITER, default 5998) walks, with design 37's start variation. SW03 / SW06 = the
# first log row of each slot walked by the teacher (-1 = never, 0 = whole slot). Mounts as d107_log_job.sh plus the teacher folder
# (as d107_tlog_job.sh). Options SPEEDS (default "0.9 1.2"; slots s03 and s06 in that order) and LOGROOT (default swlogs).
# Design 123: D123_SLOW (default empty = unchanged) is passed to d112_switch_log.py and, when set, appended to truth.txt as "slow V".
# Design 125: D123_STAND (default empty = none) is passed the same way and, when set, appended to truth.txt as "stand S".
# Planner hand-over: D129_PLANNER (default empty = teacher) is passed the same way and, when 1, appended to truth.txt as "planner".
# Design 129: D129_RESTAND (default empty = off) is passed the same way and, when 1, appended to truth.txt as "restand".
# Usage: d112_switch_job.sh GPU NAME ALPHA SEED COND SECONDS MEMBERS TEACHER_DR LEG SW03 SW06   (output in ROOT/LOGROOT/NAME)
set -uo pipefail
gpu=$1; name=$2; alpha=$3; seed=$4; cond=$5; sec=$6; members=$7; tdr=$8; leg=$9; sw03=${10}; sw06=${11}
iter=${D106_ITER:-5998}
read -r sp1 sp2 <<< "${SPEEDS:-0.9 1.2}"
root=$(cd "$(dirname "$0")/.." && pwd)
newssd=${NEWSSD:-/mnt/newssd/cjkim}
seccomp=${SIMDIST_SECCOMP:-$HOME/simdist-docker/seccomp-clone3.json}
pilot=$newssd/td/d37/pilot01
sim=$(realpath "${SIMDIST_DIR:-$HOME/simdist}")
unit=$((seed % 6))
# Design 134: D134_NUI_N (default empty) replaces the nuisance of condition n (held-out nuisance runs; logs keep the name "n").
case "$cond" in n) nui="${D134_NUI_N:-friction=0.5,add_mass=1.5,delay=1}";; 0) nui="";; *) exit 2;; esac
for m in ${members//,/ }; do test -s "$root/checkpoints/students/${m}_$((71 + unit))/params.pkl" || { echo "missing student ${m}_$((71 + unit))" >&2; exit 1; }; done
trun=$(cat "$tdr/rl_run.txt")
test -s "$tdr/rl/$trun/policies/policy_$iter.pt" || { echo "missing teacher policy $tdr/rl/$trun/policies/policy_$iter.pt" >&2; exit 1; }
mkdir -p "$root/checkpoints/models"  # mount point for the read-only world-model mount
folder="$root/${LOGROOT:-swlogs}/$name"
mkdir -p "$folder"
exec 7>"$folder/lock"
flock -n 7 || exit 1
if [[ -s "$folder/finished.txt" ]]; then exit 0; fi
extra=()
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    [[ -d $newssd/isaac-cache/${pair%%:*} ]] && extra+=(-v "$newssd/isaac-cache/${pair%%:*}:${pair#*:}")
done
for slot in s03:$sp1:$sw03 s06:$sp2:$sw06; do
    IFS=: read -r sname speed sw <<< "$slot"; dest="$folder/$sname"
    if [[ ! -s "$dest/observations.npz" ]]; then
        if [[ -e "$dest" ]]; then mv "$dest" "$dest.incomplete$(date +%s)"; fi
        mkdir -p "$dest"
        docker image inspect --format '{{.Id}}' simdist:latest > "$dest/image-id.txt"
        docker run --rm --init --security-opt "seccomp=$seccomp" --gpus "device=$gpu" --shm-size=2g \
            -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
            -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e "D53_LEG=$leg" -e "D66_NUISANCE=$nui" \
            -e "D99_MEMBERS=$members" -e "D99_UNIT=$unit" -e "D112_SWITCH=$sw" -e "D123_SLOW=${D123_SLOW:-}" -e "D123_STAND=${D123_STAND:-}" -e "D129_PLANNER=${D129_PLANNER:-}" -e "D129_RESTAND=${D129_RESTAND:-}" \
            -e SIMDIST_RL_DIR=/rl -e "D106_RUN=$trun" -e "D106_ITER=$iter" -v "$tdr/rl:/rl:ro" \
            -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$dest:/output" \
            -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
            -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$pilot/estimated/models:/workspace/simdist/checkpoints/models:ro" \
            -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
            "${extra[@]}" -w /output simdist:latest \
            python /experiment/d112_switch_log.py collect --alpha "$alpha" --speed "$speed" --seed "$seed" --active-seconds "$sec" --steps 6000 \
            > "$dest/run.log" 2>&1 || echo "collection ended early (status $?), partial log kept" >> "$dest/run.log"
    fi
    if grep -q -E "fail to launch|Cuda context manager error" "$dest/run.log" 2>/dev/null; then echo "PhysX GPU error in $dest" >&2; exit 1; fi
    test -s "$dest/observations.npz" || exit 1
done
printf '%s %s %s %s %s %s speeds %s %s switch %s %s%s\n' "$alpha" "$leg" "${nui:-none}" "$seed" "$sec" "$members/$unit teacher:$tdr/$trun/$iter vary" "$sp1" "$sp2" "$sw03" "$sw06" "${D123_SLOW:+ slow $D123_SLOW}${D123_STAND:+ stand $D123_STAND}${D129_PLANNER:+ planner}${D129_RESTAND:+ restand}" > "$folder/truth.txt"
date -Iseconds > "$folder/finished.txt"
