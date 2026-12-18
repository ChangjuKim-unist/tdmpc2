"""Design 97 development 2 (unregistered): single-log size estimates of really short logs (designs 94, 96) against the first 8 s / 15 s
of 30 s logs (designs 77/78/80/85-89), by true cap and condition: mean and spread of (log size - true), replicate A.
Usage (simdist image): d97_dev2.py"""
import sys, numpy as np
sys.path.insert(0, "/run/scripts")
from d90_lib import *
groups = {"cut": [Scores("/run/dev.npz"), Scores("/run/held.npz")], "short": [Scores("/d94/scores.npz"), Scores("/d96/scores.npz")]}
for c in "n0":
    for t in (.33, .36, .43, .48):
        s = f"{c} {t:.2f}"
        for g, Zs in groups.items():
            e, f = [], []
            for Z in Zs:
                for n in Z.logs:
                    if n.startswith(f"cap{round(t * 100)}_{c}_"):
                        T = 15 if t > .47 else 8
                        for sp in ("s03", "s06"):
                            e.append(Z.caps[np.argmin(Z.z[f"{n}/{sp}/A/fine"][Z.ticks(n, sp, T)].sum(0))] - t)
                        f.append(Z.falls([n], T)[0])
            e = np.array(e)
            s += f" | {g}: walks {len(e):3d} mean {e.mean():+.3f} sd {e.std(ddof=1):.3f} falls/log {np.mean(f):.1f}" if len(e) > 1 else f" | {g}: -"
        print(s)
