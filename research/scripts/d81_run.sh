#!/usr/bin/env bash
# Design 81 driver (in /mnt/newssd/cjkim/td/d81/run; scripts = design-67 run scripts + d79_* + d80_report.py + d81_*, with the
# D81_PPO_SEED option in d45_expert.py and d67_stage.sh): nuisance-DR retraining (d67_retrain.sh, unchanged budget) at
# U(c, c + 0.10) for each distinct design-80 corrected size c, plus two replicate true-size runs U(0.35, 0.39) (TA: PPO seed 1 as
# design 79; TB: PPO seed 2); students alone at actual cap 0.37 (d79_ev_job.sh), then the report.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
D79=/mnt/newssd/cjkim/td/d79/run
D80=/mnt/newssd/cjkim/td/d80/run
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "$D66_NUISANCE" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cp "$D80/identification.json" d80_identification.json
sha256sum scripts/d81_* scripts/d79_* scripts/d67_retrain.sh scripts/d67_stage.sh scripts/d67_expert.py scripts/d45_expert.py \
    d80_identification.json > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
echo "$(date -Iseconds) design 81 starting"
S="71 72 73 74 75 76"
mapfile -t centres < <(python3 -c "
import json
print('\n'.join(sorted({f\"{s['centre']:.2f}\" for s in json.load(open('d80_identification.json')).values() if 'centre' in s})))")
jobs=("scripts/d81_retrain_seed.sh 1 0.35 0.39 d81_ta $S" "scripts/d81_retrain_seed.sh 2 0.35 0.39 d81_tb $S")
for c in "${centres[@]}"; do
    hi=$(python3 -c "print(f'{$c + 0.10:.2f}')")
    jobs+=("scripts/d81_retrain_seed.sh 1 $c $hi d81_k$(python3 -c "print(f'{round($c * 100):03d}')") $S")
done
printf '%s\n' "${jobs[@]}" > retrain.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
for t in d81_ta_035_039:1 d81_tb_035_039:2; do
    grep -q "D81 PPO seed ${t#*:}" "${t%:*}"/dr/train.*.log || { echo "PPO seed check failed for $t"; exit 1; }
done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t evals < <(python3 - <<'PY'
import json
r = json.load(open("d80_identification.json"))
out = {f"scripts/d79_ev_job.sh d81_k{round(s['centre'] * 100):03d} {s['cond']} 0.37 {u}" for s in r.values() if "centre" in s
       for u in range(6)}
out |= {f"scripts/d79_ev_job.sh {p} {c} 0.37 {u}" for p in ("d81_ta", "d81_tb") for c in "n0" for u in range(6)}
print("\n".join(sorted(out)))
PY
)
slot "${evals[@]}"
echo "$(date -Iseconds) finished evaluations"
docker run --rm -v "$root:/run" -v "$D79:/d79:ro" -v "$D80:/d80:ro" -w /run/scripts simdist:latest \
    python d81_report.py /run /d79 /d80 /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
