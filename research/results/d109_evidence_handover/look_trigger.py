# 등록 안 함: why the evidence trigger did not fire for FL K_p 0 (no nuisance), and which cap 0.43 logs fired (design-109 test logs)
import sys
sys.path.insert(0, "/run/scripts")
import numpy as np
from d90_lib import Scores, cls
from d102_dev import Steps
for path, groups in (("/run/scores_free.npz", ("legFL0_0", "legFL0_n", "legRR0_0")), ("/run/scores_cap.npz", ("pcap43_0", "pcap30_n"))):
    F = Scores(path); S = Steps(F)
    fam = np.array(S.fam)
    legish = np.array([f not in ("none", "cap") for f in fam])
    for g in groups:
        print(g)
        for n in sorted(x for x in F.logs if x.startswith(g + "_")):
            b, r, mg, cnt = S.run([n], 10)
            parts = [S.blocks(n, sp, 10) for sp in ("s03", "s06")]
            cum = np.cumsum(np.concatenate([p[0] for p in parts]), 0)
            k = 0
            best = fam[b[k]]
            lj = cum[k, legish].min(); oj = cum[k, ~legish].min()
            fams = {}
            for f in set(fam):
                fams[f] = cum[k, fam == f].min() / cum[k, S.none]
            top = sorted(fams.items(), key=lambda x: x[1])[:3]
            print(f"  {n} 1s best {best} r {r[k]:.3f} mg(other families) {mg[k]:.3f} legish-vs-rest {oj / lj:.3f} top3 {[(a, round(float(v), 3)) for a, v in top]}")
