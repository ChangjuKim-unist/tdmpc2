"""Design 97 development 3 (unregistered): share of resampled sessions whose true cap lies more than TOL outside the retraining range
(the design-96 failure was 0.07 under it; 0.03 under or over still walked in designs 95-96), for log plans x range rules, at true
caps 0.33, 0.36, 0.43, all logs of designs 77/78/80/85-89, 94 and 96. Usage (simdist image): d97_dev3.py [FROM TO] (plan indices)"""
import sys, numpy as np
sys.path.insert(0, "/run/scripts")
from d90_lib import *
Zs = [Scores("/run/dev.npz"), Scores("/run/held.npz"), Scores("/d94/scores.npz"), Scores("/d96/scores.npz")]
rng, M, TOL = np.random.default_rng(3), 4000, 0.035
caps = Zs[0].caps
def pool(TI, TO):  # noqa: E302
    D, F = {}, {}
    for Z in Zs:
        for n in Z.logs:
            if not n.startswith("cap"): continue
            t, c, _ = n.split("_"); t = int(t[3:]) / 100
            if t not in (.33, .36, .43, .48): continue
            T = TO if t > .47 else TI
            D.setdefault((t, c), []).append(sum(Z.z[f"{n}/{s}/A/fine"][Z.ticks(n, s, T)].sum(0) for s in ("s03", "s06")))
            F.setdefault((t, c), []).append(Z.falls([n], T)[0])
    return D, F
RULES = {"c-.02 w.10": (.02, .10), "c-.03 w.10": (.03, .10), "c-.04 w.12": (.04, .12), "c-.05 w.14": (.05, .14)}
PLANS = ((8, 15, 3, 3), (5, 15, 6, 6), (5, 15, 9, 6), (8, 15, 6, 6), (5, 15, 6, 3), (5, 10, 6, 6), (5, 15, 9, 3))
for TI, TO, NI, NO in PLANS[int(sys.argv[1]):int(sys.argv[2])] if len(sys.argv) > 2 else PLANS:
    D, F = pool(TI, TO)
    for c in "n0":
        O = np.stack(D[(.48, c)])
        out, fl = {r: [] for r in RULES}, []
        for t in (.33, .36, .43):
            X = np.stack(D[(t, c)])
            e = np.array([caps[np.argmin(X[rng.choice(len(X), NI, False)].sum(0))] - (caps[np.argmin(O[rng.choice(len(O), NO, False)].sum(0))] - KNOWN) for _ in range(M)])
            fl.append(NI * np.mean(F[(t, c)]) + NO * np.mean(F[(.48, c)]))
            for r, (d, w) in RULES.items():
                lo = np.maximum(np.round(e - d, 2), .28)
                out[r].append(np.mean((t < lo - TOL - 1e-6) | (t > lo + w + TOL + 1e-6)))
        print(f"{c} {NI}x{TI}s + {NO}x{TO}s falls/session {np.mean(fl):4.1f} | " + " | ".join(f"{r}: " + " ".join(f"{x:.3f}" for x in v) for r, v in out.items()), flush=True)
