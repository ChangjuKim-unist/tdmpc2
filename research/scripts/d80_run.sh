#!/usr/bin/env bash
# Design 80 driver (in /mnt/newssd/cjkim/td/d80/run; scripts = design-67 run scripts + design-78 identification scripts + d79_* +
# d80_*): 36 fresh identification logs (cap 0.37 tests and cap 0.48 offset walks, 3 sessions x 3 logs per condition), the
# offset-corrected identification (d80_identify.py), nuisance-DR retraining at each session's centre +- 0.02 (d67_retrain.sh),
# and the retrained students alone at actual cap 0.37 in the session's condition (d79_ev_job.sh), then the report.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "$D66_NUISANCE" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d80_* scripts/d79_* scripts/d78_identify.py scripts/d77_identify.py scripts/d75_identify.py scripts/d72_identify.py \
    scripts/d71_* scripts/d67_retrain.sh scripts/d67_stage.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
echo "$(date -Iseconds) design 80 starting"
mkdir -p logs
jobs=()
for c in n 0; do
    b=$([[ $c == n ]] && echo 8800 || echo 8900)
    for k in 1 2 3; do for j in 1 2 3; do
        jobs+=("scripts/d71_ident_job.sh cap37_${c}_$((b + 10 * k + j)) 0.37 $((b + 10 * k + j)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh cap48_${c}_$((b + 40 + 10 * k + j)) 0.48 $((b + 40 + 10 * k + j)) ALL:1.0 $c")
    done; done
done
slot "${jobs[@]}"
echo "$(date -Iseconds) finished collections"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d74/run/logs:/c74:ro -v /mnt/newssd/cjkim/td/d75/run/logs:/c75:ro \
    -w /run simdist:latest python scripts/d80_identify.py /c74 /c75 /run/logs /run/identification.json /run/retrain.txt \
    > identification.txt 2>&1 || exit 1
echo "$(date -Iseconds) finished identification"
jobs=()
while read -r lo hi p; do jobs+=("scripts/d67_retrain.sh $lo $hi $p 71 72 73 74 75 76"); done < retrain.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t evals < <(python3 - <<'PY'
import json
r = json.load(open("identification.json"))
out = sorted({f"scripts/d79_ev_job.sh {s['prefix']} {s['cond']} 0.37 {u}" for s in r.values() if "prefix" in s for u in range(6)})
print("\n".join(out))
PY
)
slot "${evals[@]}"
echo "$(date -Iseconds) finished evaluations"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d79/run:/d79:ro -w /run/scripts simdist:latest \
    python d80_report.py /run /d79 /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
