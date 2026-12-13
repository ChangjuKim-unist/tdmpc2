"""Unregistered pilot for a proposed design 72 (usage: d72_seq_pilot.py ROOT MARGIN MIN_NONE [MIN_FAULT]; ROOT holds d71p/ calibration copies and d71run/logs/). Results 2026-12-14: margin 1.05, MIN_NONE 250, MIN_FAULT 150 gives 24/24 on the design-71 logs and 26/26 on older held-out logs (designs 49, 54, 55, 64, 66), median 150 scored ticks to decision, max 400; MIN_FAULT 0 accepts one design-66 fault-free nuisance log as RR 0.75 after 50 ticks.: sequential joint-residual identification. Ticks in collection order (s03 then s06). Every 50 scored
ticks: fault accepted when best != none, J(best)/J(none) < 0.98 and J(best other class)/J(best) >= MARGIN; 'none' when
J(best)/J(none) >= 0.98 after MIN ticks. Reports correctness, ticks to decision and falls before the decision."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/rml/tdmpc2/research/scripts")
import d71_identify as I, d71_pilot as D, d71_report as R
S = Path(sys.argv[1]); MARGIN = float(sys.argv[2]); MIN = int(sys.argv[3]); MINF = int(sys.argv[4]) if len(sys.argv) > 4 else 0
W, Sd = D.fit_applied(I.calibration(S / "d71p"))
H = D.hypotheses()
cls = lambda h: "none" if h == "none" else ("cap" if h.startswith("cap") else ("ALL" if h.startswith("ALL") else h[:2]))
def per_tick(rec):
    p, a, idx = rec
    out = np.zeros((len(idx), len(H)))
    for j, (name, sc, cap) in enumerate(H):
        pass
    # reuse D.scores on single ticks in blocks of 50
    rows = []
    for s in range(0, len(idx), 50):
        J = D.scores((p, a, idx[s:s + 50]), W, Sd, H)
        rows.append([J[h[0]] for h in H])
    return np.array(rows), idx
names = [h[0] for h in H]
logs = [(d.name, d) for d in sorted((S / "d71run" / "logs").iterdir())]
res = []
for name, d in logs:
    kind = name.split("_")[0]
    blocks, ticks, eps = [], [], []
    for s in [x for x in ("s03", "s06") if (d / x / "observations.npz").exists()]:
        rec = I.load(d / s)
        b, idx = per_tick(rec)
        with np.load(d / s / "observations.npz") as z: ep = z["episode"]
        for i in range(len(b)):
            last = idx[min(len(idx) - 1, 50 * i + 49)]
            blocks.append(b[i]); eps.append(len(np.unique(ep[:last + 1])) - 1 + (eps and s == "s06" and 0 or 0))
        ticks.append(len(idx))
    # falls: count episode changes cumulatively across speeds
    cum = np.cumsum(blocks, axis=0); dec = None
    falls_s03 = None
    for i, J in enumerate(cum):
        n = 50 * (i + 1)
        order = np.argsort(J); best = names[order[0]]; ratio = J[order[0]] / J[names.index("none")]
        if best != "none" and ratio < 0.98 and n >= MINF:
            other = min(J[k] for k in range(len(H)) if cls(names[k]) != cls(best))
            if other / J[order[0]] >= MARGIN:
                dec = (best, n, i); break
        elif n >= MIN and ratio >= 0.98:
            dec = ("none", n, i); break
    if dec is None:
        J = cum[-1]; best = names[int(np.argmin(J))]; ratio = J.min() / J[names.index("none")]
        dec = (best if (best != "none" and ratio < 0.98) else "none", 50 * len(cum), len(cum) - 1)
    ok = all(R.judge(kind, dec[0]))
    res.append((name, dec[0], dec[1], ok))
print(f"margin {MARGIN} min {MIN} minfault {MINF}: correct {sum(r[3] for r in res)}/{len(res)}; ticks to decision median {np.median([r[2] for r in res]):.0f} max {max(r[2] for r in res)}")
for r in res:
    if not r[3] or r[2] > 600: print("  ", r)
