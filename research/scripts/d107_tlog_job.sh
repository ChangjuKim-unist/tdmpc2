#!/usr/bin/env bash
# Design 107: d106_tlog_job.sh with design 37's start variation at every reset (d107_vary_log.py teacher), so that every seed is a
# distinct trial for a teacher. Same arguments, options and outputs; truth.txt gains the word "vary".
# Design 106: d100_log_job.sh walked by an RL teacher instead of a student ensemble (collector d106_teacher_log.py). TEACHER_DR = the
# teacher's dr folder (rl, rl_run.txt), mounted at /rl; the policy iteration is D106_ITER (default 5998 = 4998 + 1000).
# Options as d100_log_job.sh: LEG (8th argument, default ALL:1.0), SPEEDS (environment, default "0.3 0.6"; slots s03 and s06 in
# that order), LOGROOT (environment, default logs).
# Usage: [SPEEDS=...] [LOGROOT=...] d106_tlog_job.sh GPU NAME ALPHA SEED COND SECONDS TEACHER_DR [LEG]   (output in ROOT/LOGROOT/NAME)
set -uo pipefail
gpu=$1; name=$2; alpha=$3; seed=$4; cond=$5; sec=$6; tdr=$7; leg=${8:-ALL:1.0}
iter=${D106_ITER:-5998}
read -r sp1 sp2 <<< "${SPEEDS:-0.3 0.6}"
root=$(cd "$(dirname "$0")/.." && pwd)
newssd=${NEWSSD:-/mnt/newssd/cjkim}
seccomp=${SIMDIST_SECCOMP:-$HOME/simdist-docker/seccomp-clone3.json}
pilot=$newssd/td/d37/pilot01
sim=$(realpath "${SIMDIST_DIR:-$HOME/simdist}")
case "$cond" in n) nui="friction=0.5,add_mass=1.5,delay=1";; 0) nui="";; *) exit 2;; esac
trun=$(cat "$tdr/rl_run.txt")
test -s "$tdr/rl/$trun/policies/policy_$iter.pt" || { echo "missing teacher policy $tdr/rl/$trun/policies/policy_$iter.pt" >&2; exit 1; }
mkdir -p "$root/checkpoints/models"  # mount point for the read-only world-model mount
folder="$root/${LOGROOT:-logs}/$name"
mkdir -p "$folder"
exec 7>"$folder/lock"
flock -n 7 || exit 1
if [[ -s "$folder/finished.txt" ]]; then exit 0; fi
extra=()
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    [[ -d $newssd/isaac-cache/${pair%%:*} ]] && extra+=(-v "$newssd/isaac-cache/${pair%%:*}:${pair#*:}")
done
for slot in s03:$sp1 s06:$sp2; do
    speed=${slot#*:}; dest="$folder/${slot%%:*}"
    if [[ ! -s "$dest/observations.npz" ]]; then
        if [[ -e "$dest" ]]; then mv "$dest" "$dest.incomplete$(date +%s)"; fi
        mkdir -p "$dest"
        docker image inspect --format '{{.Id}}' simdist:latest > "$dest/image-id.txt"
        docker run --rm --init --security-opt "seccomp=$seccomp" --gpus "device=$gpu" --shm-size=2g \
            -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
            -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e "D53_LEG=$leg" -e "D66_NUISANCE=$nui" \
            -e SIMDIST_RL_DIR=/rl -e "D106_RUN=$trun" -e "D106_ITER=$iter" -v "$tdr/rl:/rl:ro" \
            -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$dest:/output" \
            -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
            -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$pilot/estimated/models:/workspace/simdist/checkpoints/models:ro" \
            -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
            "${extra[@]}" -w /output simdist:latest \
            python /experiment/d107_vary_log.py teacher collect --alpha "$alpha" --speed "$speed" --seed "$seed" --active-seconds "$sec" --steps 6000 \
            > "$dest/run.log" 2>&1 || echo "collection ended early (status $?), partial log kept" >> "$dest/run.log"
    fi
    if grep -q -E "fail to launch|Cuda context manager error" "$dest/run.log" 2>/dev/null; then echo "PhysX GPU error in $dest" >&2; exit 1; fi
    test -s "$dest/observations.npz" || exit 1
done
printf '%s %s %s %s %s %s speeds %s %s\n' "$alpha" "$leg" "${nui:-none}" "$seed" "$sec" "teacher:$tdr/$trun/$iter vary" "$sp1" "$sp2" > "$folder/truth.txt"
date -Iseconds > "$folder/finished.txt"
