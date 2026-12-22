"""Unregistered look before registering design 112: do leg-paralysis calibration walks separate the true leg from ALL?
Fit on design-108 student leg logs (FL/RR K_p 0) + design-101 calibration (model F, replicate A); score design-110 stage-B logs.
Variants: F = model F unchanged; P = model F refit with the leg walks pooled; C = leg-K_p-0 hypotheses scored with a model fitted
on that leg's walks only (S of model F)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/run/scripts")
import d71_identify as I, d71_pilot as D, d77_identify as M, d90_extract as X
from d90_lib import cls
H = D.hypotheses()
names = [h[0] for h in H]
fam = np.array([cls(n) for n in names])
cal = "/calib"
def leg_s(leg):
    s = np.ones(12); i = D.LEGS.index(leg); s[3 * i:3 * i + 3] = 0.0; return s
def recs(root, pat):
    out = []
    for d in sorted(Path(root).glob(pat)):
        for sp in ("s03", "s06"):
            if (d / sp / "observations.npz").exists():
                out.append(I.load(d / sp))
    return out
res = {}
for cond in "n0":
    b74, b75, one = M.S74[(cond, "A")], M.S75[(cond, "A")], np.ones(12)
    base = M.walk(cal, f"nom_{cond}_{b75 + 1}", (one, 1.0)) + M.walk(cal, f"cap40_{cond}_{b75 + 2}", (one, 0.4)) + M.walk(cal, f"all75_{cond}_{b74 + 3}", (np.full(12, 0.75), 1.0))
    WF, SF = D.fit_applied(base)
    legw = {leg: [(r, (leg_s(leg), 1.0)) for r in recs("/d8/logs", f"leg{leg}0_{cond}_*")] for leg in ("FL", "RR")}
    WP, SP = D.fit_applied(base + legw["FL"] + legw["RR"])
    WC = {leg: D.fit_applied(legw[leg])[0] for leg in legw}
    for d in sorted(Path("/d10/logs").glob(f"*_{cond}_*")):
        kind = d.name.split("_")[0]
        if kind.startswith("p") and not kind.startswith("pcap"):
            continue
        rec = I.load(d / "s03")
        jF = X.tick_scores(rec, WF, SF, H)
        jP = X.tick_scores(rec, WP, SP, H)
        jC = jF.copy()
        for leg in WC:
            i = names.index(f"{leg}0.00")
            jC[:, i] = X.tick_scores(rec, WC[leg], SF, [H[i]])[:, 0]
        for v, J in (("F", jF), ("P", jP), ("C", jC)):
            for T in (25, 50, 100):
                c = J[:T].sum(0)
                b = int(c.argmin())
                other = c[fam != fam[b]].min()
                res.setdefault((kind, cond, v, T), []).append((fam[b], c[b] / c[names.index("none")], other / c[b]))
for (kind, cond, v, T), rows in sorted(res.items()):
    fams = [r[0] for r in rows]
    u, n = np.unique(fams, return_counts=True)
    legm = [r[2] for r in rows if r[0] in ("FL", "RR", "FR", "RL")]
    print(f"{kind:8s} {cond} {v} T{T:3d} best: " + ", ".join(f"{a} {b}" for a, b in zip(u, n)) +
          (f" | leg-best margin min {min(legm):.3f} med {np.median(legm):.3f}" if legm else ""))
