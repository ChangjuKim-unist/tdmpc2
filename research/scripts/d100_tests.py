"""Design 100: test jobs as design 97 (true-size P, broad, fixed range, every identified range of the sessions), 6 units each.
Host python3; NUI and OFF from the environment. Prints one d84_job.sh line per test."""
import json
import os

pre = {float(l.split()[0]): l.split()[2] for l in open("ranges.txt")}
refs = dict(l.split() for l in open("refs.txt"))
need = set()
for cap, p in refs.items():
    ident = json.load(open("identification_%s.json" % cap))
    for c in os.environ.get("D96_CONDS", "") or "n0":  # design 134: D96_CONDS=n (held-out runs)
        need |= {(cap, p + "_ens3", c, p, 3), (cap, "d96_broad_ens", c, "d96_broad", 4), (cap, pre[0.28] + "_ens", c, pre[0.28], 4)}
    need |= {(cap, pre[s["lo"]] + "_ens", s["cond"], pre[s["lo"]], 4) for s in ident.values() if "lo" in s}
for cap, name, c, p, n in sorted(need):
    for u in range(6):
        print("scripts/d84_job.sh D84_MEMBERS=%s D66_NUISANCE=%s %s %s %s %d %s" % (
            ",".join("%s_p%d" % (p, k) for k in range(1, n + 1)), os.environ["NUI"], name, c, cap, u, os.environ["OFF"]))
