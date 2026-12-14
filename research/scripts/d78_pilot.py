"""Pilot (unregistered) on design-77 logs: size re-estimation inside the decided class.
For each log (main arm model): coarse decision (design 72), then within the decided class pick the size minimizing J over
(a) the decision ticks, (b) the first 500/1000 scored ticks, (c) every scored tick; coarse grid and fine grid (cap 0.01, K_p 0.05)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/run/scripts")
import d71_pilot as D, d72_identify as Q, d75_identify as E, d77_identify as M

def fine(cls):
    H = []
    if cls == "cap":
        for c in np.round(np.arange(0.25, 0.91, 0.01), 2): H.append((f"cap{c:.2f}", np.ones(12), float(c)))
    elif cls == "ALL":
        for k in np.round(np.arange(0.10, 0.96, 0.05), 2): H.append((f"ALL{k:.2f}", np.full(12, k), 1.0))
    else:
        i = D.LEGS.index(cls)
        for k in np.round(np.arange(0.0, 0.96, 0.05), 2):
            s = np.ones(12); s[3*i:3*i+3] = k; H.append((f"{cls}{k:.2f}", s, 1.0))
    return H

def coarse(cls):
    return [h for h in D.hypotheses() if Q.cls(h[0]) == cls]

def size_at(W, S, H, recs, limit):
    J, n = {}, 0
    for sp, (p, a, idx), ep in recs:
        ii = idx if limit is None else idx[:max(0, limit - n)]
        n += len(ii)
        if len(ii) == 0: continue
        for k, v in D.scores((p, a, ii), W, S, H).items(): J[k] = J.get(k, 0) + v
    return min(J, key=J.get) if J else None

tdir = Path("/run/logs")
logs = E.test_logs([tdir])
out = {}
for rep in "AB":
    Mo = {c: M.models("/c74", "/c75", c, rep)["main"] for c in "n0"}
    for name, cond, recs in logs:
        kind = name.split("_")[0]
        if kind == "nominal": continue
        W, S = Mo[cond]
        r = Q.sequential(W, S, D.hypotheses(), recs)
        c = Q.cls(r["decision"])
        if c == "none": continue
        row = dict(dec=r["decision"], ticks=r["ticks"])
        for lab, lim in (("dec", r["ticks"]), ("500", 500), ("1000", 1000), ("all", None)):
            row[f"coarse_{lab}"] = size_at(W, S, coarse(c), recs, lim)
            row[f"fine_{lab}"] = size_at(W, S, fine(c), recs, lim)
        out[f"{rep}/{name}"] = row
        print(rep, f"{name:16s}", " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
json.dump(out, open("/run/pilot78.json", "w"), indent=1)
