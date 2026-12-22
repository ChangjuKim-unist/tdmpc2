import sys
sys.path.insert(0, "/run/scripts")
import numpy as np
from d90_lib import Scores
from d102_dev import Steps
F = Scores("/run/scores_free.npz"); S = Steps(F)
for c in "n0":
    for n in sorted(x for x in F.logs if x.startswith(f"none_{c}_")):
        w = [int(F.cut(n, sp, 10)[2]) for sp in ("s03", "s06")]
        st = S.run([n], 10)
        b, r = st[0][-1], st[1][-1]
        d = S.decide(st, 0.998, 1.05, 10**9)
        print(n, "falls", w, "best", F.names[b], "ratio %.4f" % r, "decision", d)
