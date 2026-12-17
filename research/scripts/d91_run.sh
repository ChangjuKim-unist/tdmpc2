#!/usr/bin/env bash
# Design 91 driver (in /mnt/newssd/cjkim/td/d91/run; scripts = design-89 run scripts + d91_*): do seed-ensemble students retrained on
# the design-90 short-log ranges U(lo, lo + 0.10), lo = c - 0.02, walk at true caps 0.36 and 0.43?
# Reused students (same range, same pipeline, PPO seeds 1-4): d89_k031, d89_k033, d89_k035, d89_k036, d85_k038, d85_k039, d85_k043 and
# the true-size references d89_t_p1..3 (0.36) and d85_t_p1..3 (0.43), copied; reused tests: d89_t_ens3 (n, 0), d89_k035_ens (0) at
# 0.36; d85_k038_ens (n), d85_k039_ens (0) at 0.43. New ranges: lo = 0.30, 0.32, 0.34, 0.37 (16 retrainings). Usage: d91_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
td=/mnt/newssd/cjkim/td
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
export D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "test $D66_NUISANCE" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d91_* scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d81_* scripts/d79_* scripts/d67_* scripts/d54_slot.sh scripts/d45_expert.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
S="71 72 73 74 75 76"
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) design 91 starting"
link() { [[ -d $2 ]] || { mkdir -p "$(dirname "$2")"; cp -r "$1" "$2"; }; }
for p in d89_k031 d89_k033 d89_k035 d89_k036; do for s in 1 2 3 4; do for u in $S; do link $td/d89/run/checkpoints/students/${p}_p${s}_$u checkpoints/students/${p}_p${s}_$u; done; done; done
for p in d85_k038 d85_k039 d85_k043; do for s in 1 2 3 4; do for u in $S; do link $td/d85/run/checkpoints/students/${p}_p${s}_$u checkpoints/students/${p}_p${s}_$u; done; done; done
for s in 1 2 3; do for u in $S; do link $td/d85/run/checkpoints/students/d85_t_p${s}_$u checkpoints/students/d85_t_p${s}_$u; done; done
for u in 0 1 2 3 4 5; do
    for x in d89_t_ens3_n_s0 d89_t_ens3_0_s0 d89_k035_ens_0_s0; do link $td/d89/run/eval/0.36/$u/$x eval/0.36/$u/$x; done
    for x in d85_k038_ens_n_s0 d85_k039_ens_0_s0; do link $td/d85/run/eval/0.43/$u/$x eval/0.43/$u/$x; done
done
test_jobs() {  # PREFIX MEMBERS NAME COND CAP
    for u in 0 1 2 3 4 5; do echo "scripts/d84_job.sh D84_MEMBERS=$1 D66_NUISANCE=$D66_NUISANCE $2 $3 $4 $u 0"; done; }
m4() { echo "$1_p1,$1_p2,$1_p3,$1_p4"; }
# phase 1: the 0.43 reference ensemble and the ensembles whose students already exist
mapfile -t t1 < <(for c in n 0; do test_jobs d85_t_p1,d85_t_p2,d85_t_p3 d85_t_ens3 $c 0.43; done
    test_jobs "$(m4 d89_k031)" d89_k031_ens n 0.36; test_jobs "$(m4 d85_k043)" d85_k043_ens n 0.43
    test_jobs "$(m4 d89_k033)" d89_k033_ens 0 0.43; test_jobs "$(m4 d89_k036)" d89_k036_ens 0 0.43)
slot "${t1[@]}"
echo "$(date -Iseconds) finished tests of existing students"
# phase 2: the four new ranges
jobs=()
for s in 1 2 3 4; do for lo in 0.32 0.34 0.30 0.37; do
    hi=$(python3 -c "print(f'{$lo + 0.10:.2f}')"); p=$(python3 -c "print(f'd91_k{round($lo * 100):03d}')")
    jobs+=("scripts/d81_retrain_seed.sh $s $lo $hi ${p}_p$s $S"); done; done
printf '%s\n' "${jobs[@]}" > retrain.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
for lo in 30 32 34 37; do for s in 1 2 3 4; do
    p=d91_k0${lo}_p$s
    grep -q "D81 PPO seed $s" ${p}_0${lo}_0$((lo + 10))/dr/train.*.log || { echo "PPO seed check failed for $p"; exit 1; }
    for u in $S; do test -s "checkpoints/students/${p}_$u/params.pkl" || exit 1; done
done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t2 < <(test_jobs "$(m4 d91_k032)" d91_k032_ens n 0.36; test_jobs "$(m4 d91_k034)" d91_k034_ens n 0.36
    test_jobs "$(m4 d91_k030)" d91_k030_ens 0 0.36; test_jobs "$(m4 d91_k037)" d91_k037_ens n 0.43)
slot "${t2[@]}"
printf '%s\n' "${t1[@]}" "${t2[@]}" > tests.txt
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d91_report.py /run /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
