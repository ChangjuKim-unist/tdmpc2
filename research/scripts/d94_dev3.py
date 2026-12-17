"""Design 94 development 3 (unregistered): share of resampled sessions whose retraining range fails, per true cap and condition.
Session = N identification logs of the cap (Ti = 8 s) and N offset logs (cap 0.48, To = 15 s) drawn without replacement from all
logs of designs 77/78/80/85-89; c = raw - offset (pooled argmin, replicate A); range U(lo, lo + 0.10), lo = c - 0.02, optionally
not below FLOOR. below / above = true cap under / over the range; low = range starts under 0.28. Usage (simdist image): d94_dev3.py"""
import sys, numpy as np
sys.path.insert(0, "/run/scripts")
from d90_lib import *
Zs, rng, TI, TO = [Scores("/run/dev.npz"), Scores("/run/held.npz")], np.random.default_rng(1), 8, 15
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
        for N in (3, 6):
            if len(X) < N + 1: continue
            e = np.array([caps[np.argmin(X[rng.choice(len(X), N, False)].sum(0))] - (caps[np.argmin(O[rng.choice(len(O), N, False)].sum(0))] - KNOWN) for _ in range(M)])
            s = f"{c} true {t:.2f} logs {len(X):2d} N {N} falls {N*(np.mean(F[(t, c)])+np.mean(F[(.48, c)])):4.1f} err {e.mean()-t:+.3f} sd {e.std():.3f}"
            for floor in (0, .28):
                lo = np.maximum(np.round(e - .02, 2), floor)
                s += f" | floor {floor:.2f}: below {np.mean(t < lo - 1e-6):.3f} above {np.mean(t > lo + .1 + 1e-6):.3f} low {np.mean(lo < .28 - 1e-6):.3f}"
            print(s, flush=True)
