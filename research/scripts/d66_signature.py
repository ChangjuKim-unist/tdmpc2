"""Design 66 part A': signature-matching identification for the K_p family. The signature of a log is the vector of
log(train loss of candidate / train loss of the nominal candidate) over the 16 one-leg candidates (FR, FL, RR, RL x K_p
0, 0.25, 0.5, 0.75; the design-54 grid, also inside the design-64 grid). A template library of class centroids is built
only from earlier simulation logs with known condition: design-55 calibration (FL 0, 0.25, 0.5, 0.75, no fault), design-54
test logs (FL 0), design-64 calibration (all joints 0.2, 0.35, 0.5, 0.75, no fault) and design-64 test logs (all joints 0.35).
A new log is identified as the class of the nearest centroid (Euclidean); "no fault" is one of the classes, so a fault is
accepted only when a fault class is nearest. Writes signature.json and prints the part-A' verdicts."""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = [(leg, k) for leg in ("FR", "FL", "RR", "RL") for k in (0.0, 0.25, 0.5, 0.75)]


def signature(path):
    e = json.loads(Path(path).read_text())
    c = [tuple(x) for x in e["candidates"]]
    t = np.asarray(e["pooled_train_loss"])
    return np.log(np.array([t[c.index(b)] for b in BASE]) / t[c.index(("nominal", 1.0))])


def library(d54, d55, d64):
    lib = {}
    for k, tag in ((0.0, "000"), (0.25, "025"), (0.5, "050"), (0.75, "075"), (1.0, "100")):
        for seed in (551, 552, 553, 554, 555, 561, 562, 563, 564, 565):
            f = d55 / "logs" / f"calib_FL{tag}_{seed}" / "estimate.json"
            if f.exists():
                lib.setdefault("nominal" if k == 1.0 else f"FL{k}", []).append(signature(f))
    for log in (36, 37, 38, 39, 40, 41):
        lib.setdefault("FL0.0", []).append(signature(d54 / "logs" / f"test_{log}" / "estimate.json"))
    for k, tag in ((0.2, "020"), (0.35, "035"), (0.5, "050"), (0.75, "075"), (1.0, "100")):
        for seed in range(641, 656):
            f = d64 / "logs" / f"calib_ALL{tag}_{seed}" / "estimate.json"
            if f.exists():
                lib.setdefault("nominal" if k == 1.0 else f"ALL{k}", []).append(signature(f))
    for log in (42, 43, 44, 45, 46, 47):
        lib.setdefault("ALL0.35", []).append(signature(d64 / "logs" / f"test_{log}" / "d64_estimate.json"))
    return {k: np.mean(v, axis=0) for k, v in lib.items()}, {k: len(v) for k, v in lib.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path)
    p.add_argument("--d54", type=Path, required=True)
    p.add_argument("--d55", type=Path, required=True)
    p.add_argument("--d64", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cent, counts = library(a.d54, a.d55, a.d64)
    assert counts.get("nominal", 0) == 4 and counts.get("FL0.0", 0) == 8, counts
    rows = []
    for folder in sorted(a.logs.iterdir()):
        f = folder / "estimate_kp.json"
        if not f.exists():
            continue
        alpha, fault, nuisance, seed = (folder / "truth.txt").read_text().split()
        s = signature(f)
        d = {k: float(np.sqrt(((s - v) ** 2).sum())) for k, v in cent.items()}
        best = min(d, key=d.get)
        rows.append(dict(name=folder.name, alpha=float(alpha), fault=fault, nuisance=nuisance, identified=best,
                         distance=d[best], distance_nominal=d["nominal"], distances=d))
    kind = lambda r: "nominal" if r["alpha"] == 1.0 and r["fault"] == "ALL:1.0" else ("cap" if r["alpha"] < 1.0 else "leg")
    nominal = [r for r in rows if kind(r) == "nominal"]
    legs = [r for r in rows if kind(r) == "leg"]
    a1 = len(nominal) == 4 and all(r["identified"] == "nominal" for r in nominal)
    leg_ok = sum(r["identified"] in ("FL0.0", "FL0.25") for r in legs)
    a2 = len(legs) == 3 and leg_ok >= 2
    out = dict(templates=counts, rows=rows, A1_no_false_fault=a1, A2_leg_found=a2, leg_ok=leg_ok)
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(kind(r), r["name"], "->", r["identified"], f"d {r['distance']:.4f} d_nominal {r['distance_nominal']:.4f}")
    print(f"A'1 no false fault: {a1}; A'2 leg found: {a2} ({leg_ok}/3); templates {counts}")


if __name__ == "__main__":
    main()
