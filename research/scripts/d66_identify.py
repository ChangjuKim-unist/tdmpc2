"""Design 66 part A: identification on logs collected under sim-to-real nuisances. Torque pipeline: design-46 E1 curve
matching fitted on the design-46 calibration logs (no nuisance), acceptance = held-out ratio < 1. K_p pipeline: two-family
grid (d64_grid); a one-leg FL argmin is read with the design-55 FL templates, an all-joint argmin with the design-64
templates when available. Prints and writes identification.json with the part-A verdicts."""
import argparse
import json
from pathlib import Path

import numpy as np

import d46_calibrate

KS = (0.0, 0.25, 0.5, 0.75)
ALL_KS = (0.2, 0.35, 0.5, 0.75)


def kp_curve(e, leg, ks):
    c = [tuple(x) for x in e["candidates"]]
    t = np.asarray(e["pooled_train_loss"])
    return np.log(np.array([t[c.index((leg, k))] for k in ks]) / t[c.index(("nominal", 1.0))])


def read(templates, f):
    grid, table = np.asarray(templates["grid"]), np.asarray(templates["table"])
    return float(grid[int(np.argmin(((table - f) ** 2).sum(1)))])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path)
    p.add_argument("--cal46", type=Path, required=True, help="design-46 logs folder (cal_*)")
    p.add_argument("--cal55", type=Path, required=True, help="design-55 calibration.json")
    p.add_argument("--cal64", type=Path, help="design-64 calibration.json (optional)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cal = []
    for folder in sorted(a.cal46.iterdir()):
        if folder.name.startswith("cal_"):
            entry = d46_calibrate.load(folder)
            truth, _ = (folder / "truth.txt").read_text().split()
            entry["truth"] = round(float(truth), 2)
            cal.append(entry)
    e1 = d46_calibrate.fit_e1(cal)
    t55 = json.loads(a.cal55.read_text())["templates"]
    t64 = json.loads(a.cal64.read_text())["templates"] if a.cal64 and a.cal64.exists() else None
    rows = []
    for folder in sorted(a.logs.iterdir()):
        if not (folder / "estimate_kp.json").exists():
            continue
        alpha, leg_spec, nuisance, seed = (folder / "truth.txt").read_text().split()
        ec = json.loads((folder / "estimate_cap.json").read_text())
        cap_curve = np.log(np.asarray(ec["ratio_curve"]))
        ek = json.loads((folder / "estimate_kp.json").read_text())
        fam = ek["estimated_leg"]
        k_read = ek["estimated_k"]
        if fam == "FL":
            k_read = read(t55, kp_curve(ek, "FL", KS))
        elif fam == "ALL" and t64 is not None:
            k_read = read(t64, kp_curve(ek, "ALL", ALL_KS))
        rows.append(dict(name=folder.name, alpha=float(alpha), fault=leg_spec, nuisance=nuisance, seed=int(seed),
                         cap_accepted=bool(ec["heldout_ratio"] < 1.0), cap_heldout_ratio=float(ec["heldout_ratio"]), cap_estimate=e1(cap_curve),
                         kp_family=fam, kp_accepted=bool(ek["accepted"]), kp_heldout_ratio=float(ek["heldout_ratio"]), kp_estimate=float(k_read)))
    kind = lambda r: "nominal" if r["alpha"] == 1.0 and r["fault"] == "ALL:1.0" else ("cap" if r["alpha"] < 1.0 else "leg")
    nominal = [r for r in rows if kind(r) == "nominal"]
    caps = [r for r in rows if kind(r) == "cap"]
    legs = [r for r in rows if kind(r) == "leg"]
    a1 = all(not r["cap_accepted"] and not r["kp_accepted"] for r in nominal) and len(nominal) == 4
    cap_ok = sum(r["cap_accepted"] and 0.25 - 1e-9 <= r["cap_estimate"] <= 0.40 + 1e-9 for r in caps)
    leg_ok = sum(r["kp_accepted"] and r["kp_family"] == "FL" and r["kp_estimate"] <= 0.125 + 1e-9 for r in legs)
    a2 = cap_ok >= 2 and leg_ok >= 2 and len(caps) == 3 and len(legs) == 3
    out = dict(rows=rows, A1_no_false_fault=a1, A2_fault_found=a2, cap_ok=cap_ok, leg_ok=leg_ok)
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(kind(r), r["name"], f"cap acc {r['cap_accepted']} ratio {r['cap_heldout_ratio']:.4f} est {r['cap_estimate']:.2f} | "
              f"kp {r['kp_family']} acc {r['kp_accepted']} ratio {r['kp_heldout_ratio']:.4f} est {r['kp_estimate']:.2f}")
    print(f"A1 no false fault: {a1}; A2 fault found: {a2} (cap {cap_ok}/3, leg {leg_ok}/3)")


if __name__ == "__main__":
    main()
