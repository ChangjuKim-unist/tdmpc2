#!/usr/bin/env bash
# Design 141 orchestrator (gpu1 /mnt/newssd/cjkim/td/d141/run): rule E (sequential stop of the identification walk for ALL) against the
# frozen design-140 method on fresh sessions of the test nuisances (t1 t2 t3 t4 h3; d140_lib.py) x 12 faults, one session per cell.
# The frozen method runs end to end with the design-140 per-condition driver (d140_cond.sh) under the design-141 options: fresh seeds
# (D140_SEED_BASE 180000), evaluation offset 141000, the oracle arm only (D140_ARMS), the calibration walks of the same nuisance copied
# from design 140 (D140_CAL_FROM), range runs 95 96 97 128 130 132 134h1 139 140 + new prefix d141_. Then per condition the rule-E stage
# (d141_cond_e.sh: rule E on the same logs, its routed evaluations on the same seeds, cells_e.json) and the report (d141_report.py: E1,
# E2). Usage: d141_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9 || { echo "driver already running"; exit 1; }
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=$td/d107/run
CONDS="t1 t2 t3 t4 h3"
export D140_SEED_BASE=180000 D140_OFF=141000 D140_ARMS=oracle D140_CAL_FROM=$td/d140 D140_REUSE="95 96 97 128 130 132 134h1 139 140" D140_NEW=141
S="71 72 73 74 75 76"
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students; cp -rl "$td/$1/run/checkpoints/students/$2_$u" checkpoints/students/ 2> /dev/null || cp -r "$td/$1/run/checkpoints/students/$2_$u" checkpoints/students/; }; done; }
echo "$(date -Iseconds) d141 starting (conditions $CONDS, slot locks in $D54_LOCKDIR)"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d141* scripts/d140* scripts/d139_probe.py scripts/d138_probe.py scripts/d134_integrate.py scripts/d133_* scripts/d132_* scripts/d129_* scripts/d128_* scripts/d127_* scripts/d117_* scripts/d116_* scripts/d114_* scripts/d112_* scripts/d110_handover.py scripts/d108_* scripts/d107_* scripts/d102_* scripts/d100_* scripts/d93_* scripts/d90_lib.py scripts/d84e_* scripts/d84_* scripts/d66_* scripts/d54_slot_t.sh scripts/d53_legpatch.py scripts/d52_eval.py scripts/d37_eval.py > sources.sha256
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d140_draws.py > draws.txt || { echo "draws failed"; exit 1; }
python3 - <<'EOF' || { echo "draws differ from d140_lib.py"; exit 1; }
import sys
sys.path.insert(0, "scripts")
import d140_lib as L
got = dict(l.split() for l in open("draws.txt"))
want = {c[0]: c[1] for c in L.CONDS if c[0] in got}
assert got == want and len(got) == 6, (got, want)
EOF
# ---- ident stages ----
for c in $CONDS; do
    r=$td/d141/c_$c; mkdir -p "$r"
    [[ -d $r/scripts ]] || cp -r scripts "$r/"
    if [[ ! -s $r/ident_done.txt ]]; then
        (bash "$r/scripts/d140_cond.sh" "$c" ident >> "$r/ident.log" 2>&1; st=$?; echo "$(date -Iseconds) $c ident exit $st" >> conds.log) &
    fi
done
wait
bad=""; for c in $CONDS; do [[ -s $td/d141/c_$c/ident_done.txt ]] || bad="$bad $c"; done
[[ -z $bad ]] || { echo "ident stage failed:$bad"; exit 1; }
echo "$(date -Iseconds) finished ident stages"
# ---- retraining of the new ranges the routes use ----
cat $td/d141/c_*/needed.txt | awk '$2 ~ /^d141_/' | sort -u > retrain_ranges.txt
export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" SPEEDS="0.9 1.2"
j=()
while read -r lo p; do hi=$(python3 -c "print('%.2f' % ($lo + 0.10))"); for s in 1 2 3 4; do j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); done; done < retrain_ranges.txt
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
while read -r lo p; do
    hi=$(python3 -c "print('%.2f' % ($lo + 0.10))"); tag=$(python3 -c "print('%03d_%03d' % (round($lo * 100), round($hi * 100)))")
    for s in 1 2 3 4; do
        grep -q "D81 PPO seed $s" ${p}_p${s}_$tag/dr/train.*.log && ls ${p}_p${s}_$tag/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed ${p}_p$s"; exit 1; }
        for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
    done
done < retrain_ranges.txt
echo "$(date -Iseconds) finished retraining ($(grep -vc '^none$' retrain.txt) jobs: $(awk '{print $2}' retrain_ranges.txt | tr '\n' ' '))"
# ---- test stages ----
for c in $CONDS; do
    r=$td/d141/c_$c
    if [[ ! -s $r/test_done.txt ]]; then
        (bash "$r/scripts/d140_cond.sh" "$c" test >> "$r/test.log" 2>&1; st=$?; echo "$(date -Iseconds) $c test exit $st" >> conds.log) &
    fi
done
wait
bad=""; for c in $CONDS; do [[ -s $td/d141/c_$c/test_done.txt ]] || bad="$bad $c"; done
[[ -z $bad ]] || { echo "test stage failed:$bad"; exit 1; }
echo "$(date -Iseconds) finished test stages"
# ---- rule-E stages ----
for c in $CONDS; do
    r=$td/d141/c_$c
    if [[ ! -s $r/e_done.txt ]]; then
        (bash "$r/scripts/d141_cond_e.sh" "$c" >> "$r/e.log" 2>&1; st=$?; echo "$(date -Iseconds) $c rule-E exit $st" >> conds.log) &
    fi
done
wait
bad=""; for c in $CONDS; do [[ -s $td/d141/c_$c/e_done.txt ]] || bad="$bad $c"; done
[[ -z $bad ]] || { echo "rule-E stage failed:$bad"; exit 1; }
echo "$(date -Iseconds) finished rule-E stages"
docker run --rm -v "$td/d141:/d141:ro" -v "$root:/run" -w /run simdist:latest python scripts/d141_report.py $(for c in $CONDS; do echo /d141/c_$c; done) > report.tmp 2>&1 && mv report.tmp report.txt || { echo "report failed"; exit 1; }
grep '^VERDICT' report.txt > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
