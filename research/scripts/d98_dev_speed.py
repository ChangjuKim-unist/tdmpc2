"""Design 98 side analysis (unregistered, CPU only): can the identification walks use one speed and fall less?
Falls per walking second by speed, and resampled sessions of the design-97 plan (6 identification logs, 6 offset logs at cap 0.48,
180 s of walking) with the same walking time spent at both speeds (5 + 5 s / 10 + 10 s), at 0.3 m/s only (10 s / 20 s) or at
0.6 m/s only. Only the 30 s logs of designs 77/78/80/85-89 (dev.npz, held.npz) are long enough for the one-speed plans, so every plan
is drawn from them. c = argmin(ident) - (argmin(offset) - 0.48), replicate A; lo = max(c - 0.02, 0.28); a session misses when the
true cap is more than 0.035 outside U(lo, lo + 0.10). Usage: d98_dev_speed.py DIR (with dev.npz, held.npz)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import KNOWN, Scores  # noqa: E402

d = Path(sys.argv[1])
Zs = [Scores(str(d / "dev.npz")), Scores(str(d / "held.npz"))]
caps = Zs[0].caps
W = {}  # (true cap, cond) -> list of {speed: (Z, name)}
for Z in Zs:
    for n in Z.logs:
        if not n.startswith("cap"):
            continue
        t, c, _ = n.split("_")
        W.setdefault((int(t[3:]) / 100, c), []).append((Z, n))


def walk(Z, n, sp, T):
    """(score vector over the first T walking seconds, walking falls, walking seconds)."""
    end, secs, falls, _ = Z.cut(n, sp, T)
    return Z.z[f"{n}/{sp}/A/fine"][Z.ticks(n, sp, T)].sum(0), falls, secs


print("## Falls per walking minute by speed (30 s walks, whole walk)\n")
print("|true cap · cond|logs|0.3 m/s|0.6 m/s|")
print("|---|---:|---:|---:|")
for k in sorted(W):
    r = {}
    for sp in ("s03", "s06"):
        f = [walk(Z, n, sp, None)[1:] for Z, n in W[k]]
        r[sp] = 60 * sum(x[0] for x in f) / max(1e-9, sum(x[1] for x in f))
    print(f"|{k[0]:.2f} · {k[1]}|{len(W[k])}|{r['s03']:.1f}|{r['s06']:.1f}|")

PLANS = {"both speeds": {"s03": (5, 10), "s06": (5, 10)}, "0.3 m/s only": {"s03": (10, 20)}, "0.6 m/s only": {"s06": (10, 20)}}
cache = {}


def logvec(Z, n, plan, which):
    key = (id(Z), n, plan, which)
    if key not in cache:
        v, f = 0, 0
        for sp, T in PLANS[plan].items():
            s, falls, _ = walk(Z, n, sp, T[which])
            v, f = v + s, f + falls
        cache[key] = (v, f)
    return cache[key]


rng, M, TOL = np.random.default_rng(4), 3000, 0.035
print("\n## Resampled sessions (6 identification + 6 offset logs, 180 s walking)\n")
print("|true cap · cond|plan|falls/session|bias|sd|miss > 0.035|")
print("|---|---|---:|---:|---:|---:|")
for c in "n0":
    O = W[(KNOWN, c)]
    for t in sorted({k[0] for k in W if k[1] == c and k[0] < 0.47}):
        X = W[(t, c)]
        if len(X) < 8:
            continue
        for plan in PLANS:
            e, fs = [], []
            for _ in range(M):
                xi = [logvec(*X[i], plan, 0) for i in rng.choice(len(X), 6, False)]
                oi = [logvec(*O[i], plan, 1) for i in rng.choice(len(O), 6, False)]
                est = caps[np.argmin(sum(x[0] for x in xi))] - (caps[np.argmin(sum(o[0] for o in oi))] - KNOWN)
                e.append(est - t)
                fs.append(sum(x[1] for x in xi) + sum(o[1] for o in oi))
            e = np.array(e)
            lo = np.maximum(np.round(t + e - 0.02, 2), 0.28)
            miss = np.mean((t < lo - TOL - 1e-9) | (t > lo + 0.10 + TOL + 1e-9))
            print(f"|{t:.2f} · {c}|{plan}|{np.mean(fs):.1f}|{e.mean():+.3f}|{e.std():.3f}|{miss:.3f}|")
