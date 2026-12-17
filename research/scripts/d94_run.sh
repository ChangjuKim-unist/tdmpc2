#!/usr/bin/env bash
# Design 94 driver (/mnt/newssd/cjkim/td/d94/run): end-to-end at true cap 0.33 on fresh short logs, retraining range floored at 0.28.
# (1) 12 sessions (6 n, 6 0) x 3 identification logs (8 s per speed) and 3 offset logs (cap 0.48, 15 s per speed); (2) design-90 size,
# range U(lo, lo + 0.10), lo = max(c - 0.02, 0.28); (3) ranges without design-93 students are retrained (PPO seeds 1-4, design-93
# distillation); (4) the range's 4-seed ensemble at cap 0.33 in the session's condition; tests already made in design 93 are copied.
# The fixed range U(0.28, 0.38) is tested in both conditions (reported). Usage: d94_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td; old=$td/d93/run
export D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=240
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
CAP=0.33 BN=10200 B0=10400 NSESS=6 S="71 72 73 74 75 76"
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt
echo "cap $CAP base_n $BN base_0 $B0 sessions $NSESS ident 8 s offset 15 s floor 0.28 rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d91_report.py scripts/d41_*.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d54_slot.sh scripts/d45_expert.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d94 starting"
jobs=()
for k in $(seq 1 $NSESS); do for c in n 0; do
    b=$([[ $c == n ]] && echo $BN || echo $B0)
    for j in 1 2 3; do
        jobs+=("scripts/d94_log_job.sh cap33_${c}_$((b + 10 * k + j)) $CAP $((b + 10 * k + j)) $c 8")
        jobs+=("scripts/d94_log_job.sh cap48_${c}_$((b + 100 + 10 * k + j)) 0.48 $((b + 100 + 10 * k + j)) $c 15")
    done; done; done
printf '%s\n' "${jobs[@]}" > logs.txt
slot "${jobs[@]}"
[[ $(ls logs/*/finished.txt | wc -l) == $((NSESS * 12)) ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs"
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores.npz "/run/logs:cap*" > extract.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d94_identify.py scores.npz identification.json $CAP $BN $B0 $NSESS > identification.txt 2>&1 || exit 1
echo "$(date -Iseconds) finished identification"
python3 - "$old" > ranges.txt <<'PY' || exit 1
import json, os, sys
los = sorted({s["lo"] for s in json.load(open("identification.json")).values() if "lo" in s} | {0.28})
for lo in los:
    have = os.path.isdir(f"{sys.argv[1]}/checkpoints/students/d93_k{round(lo * 100):03d}_p4_76")
    print(f"{lo:.2f} {lo + 0.10:.2f} d{93 if have else 94}_k{round(lo * 100):03d}")
PY
jobs=()
for s in 1 2 3 4; do while read -r lo hi p; do
    if [[ $p == d93_* ]]; then for u in $S; do [[ -d checkpoints/students/${p}_p${s}_$u ]] || cp -r "$old/checkpoints/students/${p}_p${s}_$u" checkpoints/students/; done
    else jobs+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${jobs[@]:-none}" > retrain.txt
if ((${#jobs[@]})); then slot "${jobs[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    t=$(python3 -c "print(f'{round($lo * 100):03d}_{round($hi * 100):03d}')")
    if [[ $p == d94_* ]]; then grep -q "D81 PPO seed $s" ${p}_p${s}_$t/dr/train.*.log || { echo "PPO seed check failed for $p seed $s"; exit 1; }; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
for u in 0 1 2 3 4 5; do
    mkdir -p eval/$CAP/$u
    for x in d93_t_ens3_n_s0 d93_t_ens3_0_s0 d93_k028_ens_0_s0 d93_k029_ens_0_s0 d93_k031_ens_n_s0 d93_k032_ens_n_s0; do
        [[ -d eval/$CAP/$u/$x ]] || cp -r "$old/eval/$CAP/$u/$x" eval/$CAP/$u/; done
done
mapfile -t t < <(NUI="$NUI" CAP=$CAP python3 - <<'PY'
import json, os
pre = {float(l.split()[0]): l.split()[2] for l in open("ranges.txt")}
need = {(pre[s["lo"]], s["cond"]) for s in json.load(open("identification.json")).values() if "lo" in s} | {(pre[0.28], c) for c in "n0"}
for p, c in sorted(need):
    for u in range(6):
        if not os.path.isdir(f"eval/{os.environ['CAP']}/{u}/{p}_ens_{c}_s0"):
            print(f"scripts/d84_job.sh D84_MEMBERS={','.join(f'{p}_p{k}' for k in (1, 2, 3, 4))} D66_NUISANCE={os.environ['NUI']} {p}_ens {c} {os.environ['CAP']} {u} 0")
PY
)
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d94_report.py /run /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
