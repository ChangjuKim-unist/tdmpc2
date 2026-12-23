"""Design 114 (recorded only): per fault-free log, the 20 s evidence of the log alone under replicate A (34 class hypotheses): best
hypothesis, J ratio best / none, margin to the other families, walking falls. Logs whose best hypothesis is not "none" or that fell
are listed; then a summary (median ratio, logs with ratio < 0.998). Same calculation as the unregistered design-111 look (look_ff.py).
Usage (simdist image): d114_ff_ratio.py SCORES.npz [SCORES.npz ...]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores, cls  # noqa: E402

for path in sys.argv[1:]:
    Z = Scores(path)
    none, fam, rs = Z.names.index("none"), np.array([cls(h) for h in Z.names]), []
    for n in Z.logs:
        if not n.startswith("none_"):
            continue
        c = sum(Z.z[f"{n}/{s}/A/coarse"].sum(0, dtype=np.float64) for s in ("s03", "s06"))
        b = int(c.argmin())
        r, mg = c[b] / c[none], c[fam != fam[b]].min() / c[b]
        falls = sum(int(Z.z[f"{n}/{s}/fall"][-1]) for s in ("s03", "s06"))
        rs.append(r)
        if (b != none and mg > 1.002) or falls:
            print(f"{Path(path).name} {n} best {Z.names[b]} r {r:.4f} margin {mg:.3f} falls {falls}")
    rs = np.array(rs)
    print(f"{Path(path).name}: fault-free logs {len(rs)}, median ratio {np.median(rs):.4f}, ratio < 0.998: {(rs < 0.998).sum()}, best not none: {(rs < 1).sum()}")
