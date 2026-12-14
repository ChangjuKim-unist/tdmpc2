"""Design 77: joint-residual identification of faults whose size lies between the hypothesis-grid points (off-grid), with a
joint model fitted on a short target-robot calibration (design 74/75 machinery, sequential rule of design 72, hypotheses of
design 71 unchanged).

Test logs (this design's collection, d71_ident_job.sh, seeds 82xx with the design-66 nuisances, 83xx without):
  nominal, cap33 (torque cap 0.33), cap48 (0.48), legFL10 (FL K_p 0.10), legRL40 (RL K_p 0.40), all60 (all-joint K_p 0.60).
Correct decision = the true class and one of the two neighbouring grid sizes (NEIGHBOURS); nominal = none.
Calibration models, per replicate (A, B) and condition (n, 0), all fitted with d71_pilot.fit_applied on target-robot walks:
  main     nominal + cap 0.4 (design 75 walks) + all-joint K_p 0.75 (design 74 walk)   (the design-76 hardware plan)
  nomcap   nominal + cap 0.4                                                          (hardware Q2b)
  d75      nominal + cap 0.4 + all-joint K_p 0.35 (design 75 main)
  large    design-55/64 calibration of designs 71-73 (reference, one model)
Usage: d77_identify.py C74 C75 LARGE_CALIB OUT.json TEST_LOGDIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
import d72_identify as Q  # noqa: E402
import d75_identify as E  # noqa: E402

NEIGHBOURS = {"nominal": ("none",), "cap33": ("cap0.30", "cap0.35"), "cap48": ("cap0.45", "cap0.50"),
              "legFL10": ("FL0.00", "FL0.25"), "legRL40": ("RL0.25", "RL0.50"), "all60": ("ALL0.50", "ALL0.75")}
CLASS = {"nominal": "none", "cap33": "cap", "cap48": "cap", "legFL10": "FL", "legRL40": "RL", "all60": "ALL"}
STRONG, MODERATE = ("cap33", "legFL10"), ("cap48", "legRL40", "all60")
S74 = {("n", "A"): 7700, ("0", "A"): 7800, ("n", "B"): 7710, ("0", "B"): 7810}
S75 = {("n", "A"): 7900, ("0", "A"): 8100, ("n", "B"): 7910, ("0", "B"): 8110}


def walk(root, name, setting):
    return [(I.load(Path(root) / name / sp), setting) for sp in ("s03", "s06")]


def models(c74, c75, cond, rep):
    b74, b75 = S74[(cond, rep)], S75[(cond, rep)]
    one = np.ones(12)
    nom = walk(c75, f"nom_{cond}_{b75 + 1}", (one, 1.0))
    cap = walk(c75, f"cap40_{cond}_{b75 + 2}", (one, 0.4))
    a35 = walk(c75, f"all35_{cond}_{b75 + 3}", (np.full(12, 0.35), 1.0))
    a75 = walk(c74, f"all75_{cond}_{b74 + 3}", (np.full(12, 0.75), 1.0))
    return {"main": D.fit_applied(nom + cap + a75), "nomcap": D.fit_applied(nom + cap), "d75": D.fit_applied(nom + cap + a35)}


def logs_falls(folder):
    """Falls in the whole log: episode changes after the first scored tick (design-72 count), summed over speeds."""
    out = 0
    for s in ("s03", "s06"):
        f = folder / s / "observations.npz"
        if f.exists():
            p, a, idx = I.load(folder / s)
            with np.load(f) as d:
                ep = d["episode"]
            out += Q.falls_until(ep, idx, len(ep) - 1)
    return out


def run_arm(pick, logs, H):
    rows = {}
    for name, cond, recs, fl in logs:
        kind = name.split("_")[0]
        W, S = pick(cond)
        r = Q.sequential(W, S, H, recs)
        dec = r["decision"]
        r.update(kind=kind, cond=cond, falls_log=fl, ok=bool(dec in NEIGHBOURS[kind] and not r["undecided"]),
                 class_ok=bool(Q.cls(dec) == CLASS[kind]), wrong_class=bool(dec != "none" and Q.cls(dec) != CLASS[kind]))
        rows[name] = r
    by = lambda ks: [r for r in rows.values() if r["kind"] in ks]  # noqa: E731
    c1 = all(r["ok"] for r in by(("nominal",)))
    c2 = all(r["ok"] for r in by(STRONG))
    c3 = not any(r["wrong_class"] for r in by(MODERATE))
    ticks = [r["ticks"] for r in rows.values()]
    summary = {k: dict(correct=sum(r["ok"] for r in by((k,))), n=len(by((k,))),
                       decisions=sorted(r["decision"] for r in by((k,))),
                       none=sum(r["decision"] == "none" for r in by((k,))),
                       falls_log=[r["falls_log"] for r in by((k,))]) for k in NEIGHBOURS}
    return dict(C1=c1, C2=c2, C3=c3, passed=bool(c1 and c2 and c3), per_kind=summary, median_ticks=float(np.median(ticks)),
                max_ticks=int(max(ticks)), undecided=sum(r["undecided"] for r in rows.values()), logs=rows)


def main():
    c74, c75, large, out, tdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
    H = D.hypotheses()
    logs = [(n, c, recs, logs_falls(tdir / n)) for n, c, recs in E.test_logs([tdir])]
    res = {}
    for rep in ("A", "B"):
        M = {c: models(c74, c75, c, rep) for c in "n0"}
        res[rep] = {}
        for arm in ("main", "nomcap", "d75"):
            v = run_arm(lambda c, arm=arm: M[c][arm], logs, H)
            res[rep][arm] = v
            print(f"replicate {rep} {arm}: passed {v['passed']} (C1 {v['C1']}, C2 {v['C2']}, C3 {v['C3']}), median {v['median_ticks']:.0f}, "
                  f"max {v['max_ticks']}, undecided {v['undecided']}", flush=True)
            for k, s in v["per_kind"].items():
                print(f"   {k:8s} {s['correct']}/{s['n']} {s['decisions']} falls/log {s['falls_log']}", flush=True)
    WL = D.fit_applied(I.calibration(large))
    v = run_arm(lambda c: WL, logs, H)
    res["large"] = v
    print(f"large reference: passed {v['passed']} (C1 {v['C1']}, C2 {v['C2']}, C3 {v['C3']})", flush=True)
    for k, s in v["per_kind"].items():
        print(f"   {k:8s} {s['correct']}/{s['n']} {s['decisions']}", flush=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
