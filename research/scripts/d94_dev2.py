"""Design 94 development 2 (unregistered): many short starts versus few long walks, and how the walks are combined.
Logs of designs 77/78/80/85-89 pooled per condition; random groups of N logs (2 speeds each, first T walking s).
Spread corrected for sampling without replacement. Usage (simdist image): d94_dev2.py"""
import sys, numpy as np
sys.path.insert(0, "/run/scripts")
from d90_lib import *
Zs = [Scores("/run/dev.npz"), Scores("/run/held.npz")]
rng = np.random.default_rng(0)
caps = Zs[0].caps
def J(T):
    """{(true, cond, rep): (logs, speeds, caps) summed scores}"""
    out = {}
    for Z in Zs:
        for n in Z.logs:
            if not n.startswith("cap"): continue
            t, c, b = n.split("_"); t = int(t[3:]) / 100
            if t < .3: continue
            for r in "AB":
                out.setdefault((t, c, r), []).append(np.stack([Z.z[f"{n}/{s}/{r}/fine"][Z.ticks(n, s, T)].sum(0) for s in ("s03", "s06")]))
    return {k: np.stack(v) for k, v in out.items()}
def est(X, how):
    if how == "pool": return caps[np.argmin(X.sum((0, 1)))]
    w = caps[np.argmin(X, -1)].ravel()  # one size per walk
    if how == "mean": return w.mean()
    if how == "median": return np.median(w)
    if how == "logpool_mean": return caps[np.argmin(X.sum(1), -1)].mean()
for T in (3, 5, 8, 10, 15):
    D = J(T)
    for c in "n0":
        for how in ("pool", "mean", "median"):
            s = f"T {T:2d} {c} {how:6s}"
            for N in (3, 6, 9):
                for what in ("raw", "off"):
                    sd, mu = [], []
                    for (t, cc, r), X in D.items():
                        if cc != c or (what == "off") != (abs(t - .48) < 1e-6) or len(X) < 1.3 * N: continue
                        e = np.array([est(X[rng.choice(len(X), N, False)], how) for _ in range(300)]) - t
                        sd.append(e.var(ddof=1) / (1 - N / len(X))); mu.append(e.mean())
                    s += f" | N{N} {what} {np.mean(mu):+.3f} sd {np.sqrt(np.mean(sd)):.3f}" if sd else f" | N{N} {what} -"
            print(s, flush=True)
