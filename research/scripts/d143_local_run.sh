#!/usr/bin/env bash
# Design 143 driver, local RTX 3060 (/home/rml/td_local/d143/run, scripts built by d143_local_setup.sh): train the walker W = d143_ka
# (d105 pipeline, the d121_ka recipe: cap U(0.28, 0.38) rows and every-joint K_p U(0.30, 0.80) rows with probability 0.5 each, nuisance
# DR as design 95, PPO 1000 iterations from model_4999, 6 pooled DAgger rounds labelled at 0.3/0.6 m/s, PPO seeds 1-4, students 71-76,
# mixture seed base 1210), then walk the design's logs (d143_walk.py plan: walkers R = d95_k028 and W, 9 cells x 6 dev nuisances x 2
# seeds, identification speeds 0.9/1.2, re-stand harness), one simulator job at a time (d54_slot_local.sh: time limits, one retry,
# waits for the GPU to hold only the display), then the report. Usage: d143_local_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9 || { echo "driver already running"; exit 1; }
td=/home/rml/td_local/newssd/td
export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
export D105_PLEG=0.5 D105_KLEG=0.30,0.80 D105_LEGS=ALL D105_SPEEDS=0.3,0.6 D105_SEED_BASE=1210
export SPEEDS="0.9 1.2" D129_RESTAND=1 D54_LOCAL_WAIT_MIB=1500
S="71 72 73 74 75 76"
slot1() { printf '%s\n' "$@" | xargs -r -P 1 -L 1 bash scripts/d54_slot_local.sh; }
echo "$(date -Iseconds) d143 local starting (repo $(cat repo_commit.txt))"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
git -C "$HOME/simdist" rev-parse HEAD > simdist-commit.txt
sha256sum scripts/d143_* scripts/d105_* scripts/d107_log_job.sh scripts/d107_vary_log.py scripts/d100_collect_log.py scripts/d129_restand.py \
    scripts/d54_slot_local.sh scripts/d67_* scripts/d45_expert.py scripts/d37_*.py scripts/d41_*.py scripts/leg_fault.py scripts/d62_hold.py > sources.sha256
mkdir -p checkpoints/students logs
# ---- reference walker R (local mirror of design 95) ----
for s in 1 2 3 4; do for u in $S; do d=checkpoints/students/d95_k028_p${s}_$u
    [[ -s $d/params.pkl ]] || { mkdir -p "$d" && cp -r "$td/d95/run/checkpoints/students/d95_k028_p${s}_$u/." "$d/"; }; done; done
n=$(ls checkpoints/students/d95_k028_p?_7?/params.pkl 2> /dev/null | wc -l)
((n == 24)) || { echo "reference walker incomplete: $n of 24 params.pkl"; exit 1; }
# ---- train W ----
tr=(); for s in 1 2 3 4; do tr+=("scripts/d105_slotjob.sh none $s 0.28 0.38 d143_ka_p$s $S"); done
printf '%s\n' "${tr[@]}" > retrain.txt
slot1 "${tr[@]}"
for s in 1 2 3 4; do
    t=d143_ka_p${s}_028_038
    [[ -s $t/finished.txt ]] || { echo "training not finished: $t"; exit 1; }
    for k in "D81 PPO seed $s" "D85 PPO iterations 1000" "D105 mixture attached: P_LEG 0.5, leg K_p scale U(0.3, 0.8)" "D105 legs \['ALL'\]"; do
        grep -q "$k" $t/dr/train.*.log || { echo "training check failed for $t: $k"; exit 1; }; done
    ls $t/dr/rl/*/model_5998.pt > /dev/null || { echo "missing model_5998 in $t"; exit 1; }
    for r in 1 6; do grep -q "D105 labelling speeds \[0.3,0.6\]" $t/dagger/collect/dagger/r$r/shared/run.*.log || { echo "speed check failed for $t round $r"; exit 1; }; done
    for u in $S; do test -s checkpoints/students/d143_ka_p${s}_$u/params.pkl || { echo "missing student d143_ka_p${s}_$u"; exit 1; }; done
done
echo "$(date -Iseconds) finished training W (checks ok)"
# ---- logs ----
docker run --rm -v "$root/scripts:/s:ro" -w /s simdist:latest python -c "
import d143_walk as W
for w, cell, alpha, leg, nn, d66, letter, s, name in W.plan():
    print(f'scripts/d143_log.sh {d66 or \"-\"} {name} {alpha:.2f} {s} {letter} 10 {W.WALKERS[w]} {leg}')
" > logs.txt || { echo "log plan failed"; exit 1; }
mapfile -t LG < logs.txt
slot1 "${LG[@]}"
echo "$(date -Iseconds) finished logs ($(ls logs/*/finished.txt 2> /dev/null | wc -l) of ${#LG[@]})"
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d129_restand_check.py '/run/logs/*' > restand.txt 2>&1 || echo "restand check failed" >> restand.txt
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d143_walk.py /run > report.tmp 2>&1 && mv report.tmp report.txt || { mv report.tmp report_failed.txt; echo "report failed"; exit 1; }
grep '^VERDICT' report.txt > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
