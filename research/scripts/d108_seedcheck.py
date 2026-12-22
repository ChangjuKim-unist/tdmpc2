"""Design 108: distinctness check on the d107_seed_audit.py table (stdin). Every cell must have as many distinct trajectories as logs.
Prints the cells and "SEEDS distinct" or "SEEDS NOT distinct: ..." (exit 1). Host python3."""
import sys

bad, n = [], 0
for line in sys.stdin:
    f = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(f) < 4 or not f[2].isdigit():
        continue
    n += 1
    logs, distinct = int(f[2]), int(f[3])
    print("%s %s: logs %d, distinct %d" % (f[0], f[1], logs, distinct))
    if logs == 0 or distinct != logs:
        bad.append(f[1])
if bad or n == 0:
    print("SEEDS NOT distinct: %s" % (bad or "no cells"))
    sys.exit(1)
print("SEEDS distinct (%d cells)" % n)
