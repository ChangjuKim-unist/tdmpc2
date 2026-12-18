"""Design 97 development (unregistered): range misses and log falls per session for more identification or offset logs, by true cap
and condition (TI and TO seconds per walk from argv, default 8 and 15). Sessions resampled without replacement from the logs of designs 77/78/80/85-89 (30 s logs cut to 8 s / 15 s) and the
really short logs of design 94 (cap 0.33). c = raw - offset (pooled argmin, replicate A); lo = max(c - 0.02, 0.28), U(lo, lo + 0.10).
below / above = true cap under / over the range. Usage (simdist image): d97_dev.py [TI TO with-d96]"""
import sys, numpy as np
sys.path.insert(0, "/run/scripts")
from d90_lib import *
Zs = [Scores("/run/dev.npz"), Scores("/run/held.npz"), Scores("/d94/scores.npz")] + ([Scores("/d96/scores.npz")] if len(sys.argv) > 3 else [])
rng = np.random.default_rng(2)
TI, TO = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (8, 15)
caps, D, F = Zs[0].caps, {}, {}
for Z in Zs:
    for n in Z.logs:
        if not n.startswith("cap"): continue
        t, c, _ = n.split("_"); t = int(t[3:]) / 100
        if t < .3 or .39 < t < .41: continue
        T = TO if t > .47 else TI
        D.setdefault((t, c), []).append(sum(Z.z[f"{n}/{s}/A/fine"][Z.ticks(n, s, T)].sum(0) for s in ("s03", "s06")))
        F.setdefault((t, c), []).append(Z.falls([n], T)[0])
M = 4000
for c in "n0":
    O = np.stack(D[(.48, c)])
    for t in sorted({k[0] for k in D if k[0] < .47}):
        X = np.stack(D[(t, c)])
        s = f"{c} true {t:.2f} Ti {TI:g} To {TO:g} logs {len(X):2d}/{len(O)}"
        for NI, NO in ((3, 3), (6, 6), (9, 6)) if len(sys.argv) > 3 else ((3, 3), (6, 3), (3, 6), (6, 6)):
            if len(X) < NI + 2: continue
            e = np.array([caps[np.argmin(X[rng.choice(len(X), NI, False)].sum(0))] - (caps[np.argmin(O[rng.choice(len(O), NO, False)].sum(0))] - KNOWN) for _ in range(M)])
            lo = np.maximum(np.round(e - .02, 2), .28)
            s += f" | {NI}+{NO} falls {NI * np.mean(F[(t, c)]) + NO * np.mean(F[(.48, c)]):4.1f} sd {e.std():.3f} below {np.mean(t < lo - 1e-6):.3f} above {np.mean(t > lo + .1 + 1e-6):.3f}"
        print(s, flush=True)
