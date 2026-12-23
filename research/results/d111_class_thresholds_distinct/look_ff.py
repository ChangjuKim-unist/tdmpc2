"""Unregistered look: fault-free logs (design-111 development set) whose own 20 s evidence favours a fault, with falls; raw and fall-masked."""
import sys
sys.path.insert(0, "/run/scripts")
import numpy as np
from d90_lib import Scores, cls
for path in sys.argv[1:]:
    Z = Scores(path); none = Z.names.index("none"); fam = np.array([cls(h) for h in Z.names])
    for n in Z.logs:
        if not n.startswith("none_"):
            continue
        c = sum(Z.z[f"{n}/{s}/A/coarse"].sum(0, dtype=np.float64) for s in ("s03", "s06"))
        b = int(c.argmin()); r = c[b] / c[none]; mg = c[fam != fam[b]].min() / c[b]
        falls = sum(int(Z.z[f"{n}/{s}/fall"][-1]) for s in ("s03", "s06"))
        if b != none or falls:
            print(path.split("/")[-1], n, "best", Z.names[b], "r %.4f margin %.3f falls %d" % (r, mg, falls))
