"""Design 55 stage 1: read the one-leg K_p scale by matching the frozen-model loss curve of the identified leg to templates
from simulation logs with known scale (design-46 E1 curve matching). Writes logs/test_LOG/estimate.json (calibrated) and
calibration.json in the run root, and prints the stage-1 verdict."""
import argparse
import json
from pathlib import Path

import numpy as np

KS = (0.0, 0.25, 0.5, 0.75)                 # candidate scales on the identified leg (design-54 grid)
TRUE = (0.0, 0.25, 0.5, 0.75, 1.0)          # calibration truths
SETS = {"A": (551, 552, 553, 554, 555), "B": (561, 562, 563, 564, 565)}
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
TEST = (36, 37, 38, 39, 40, 41)


def curve(estimate, leg):
    c = [tuple(x) for x in estimate["candidates"]]
    t = np.asarray(estimate["pooled_train_loss"])
    nominal = t[c.index(("nominal", 1.0))]
    return np.log(np.array([t[c.index((leg, k))] for k in KS]) / nominal)


def templates(curves):
    """curves: {truth: [curve,...]} -> (GRID.size, len(KS)) interpolated mean templates."""
    mean = np.array([np.mean(curves[k], axis=0) for k in TRUE])
    return np.stack([np.interp(GRID, TRUE, mean[:, j]) for j in range(len(KS))], axis=1)


def read(table, f):
    return float(GRID[int(np.argmin(((table - f) ** 2).sum(1)))])


def calibration_name(leg, k, seed):
    return f"calib_{leg}{round(100 * k):03d}_{seed}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--leg", default="FL")
    a = p.parse_args()
    logs = a.root / "logs"
    cal = {}
    for s, seeds in SETS.items():
        for k, seed in zip(TRUE, seeds):
            e = json.loads((logs / calibration_name(a.leg, k, seed) / "estimate.json").read_text())
            cal[(s, k)] = dict(seed=seed, curve=curve(e, a.leg), argmin=(e["estimated_leg"], e["estimated_k"]),
                               heldout_ratio=e["heldout_ratio"], accepted=e["accepted"])
    cv = []
    for fit, held in (("A", "B"), ("B", "A")):
        table = templates({k: [cal[(fit, k)]["curve"]] for k in TRUE})
        for k in TRUE:
            est = read(table, cal[(held, k)]["curve"])
            cv.append(dict(fit=fit, held=held, truth=k, estimate=est, error=abs(est - k)))
    cv_error = float(np.mean([r["error"] for r in cv]))
    table = templates({k: [cal[(s, k)]["curve"] for s in SETS] for k in TRUE})
    tests = {}
    for log in TEST:
        folder = logs / f"test_{log}"
        e54 = json.loads((folder / "d54_estimate.json").read_text())
        leg = e54["estimated_leg"]
        if leg != a.leg:
            raise SystemExit(f"log {log}: identified leg {leg} has no calibration set (only {a.leg})")
        f = curve(e54, leg)
        k = read(table, f)
        out = dict(e54, estimated_k=k, d54_estimated_k=e54["estimated_k"], calibrated_curve=f.tolist(), method="design 55 E1")
        tests[log] = dict(leg=leg, k=k, d54_k=e54["estimated_k"], accepted=e54["accepted"], curve=f.tolist())
        tmp = folder / "estimate.partial"
        tmp.write_text(json.dumps(out, indent=2) + "\n")
        tmp.replace(folder / "estimate.json")
    near = sum(t["k"] <= 0.125 for t in tests.values())
    passed = bool(cv_error <= 0.125 and near >= 5)
    result = dict(leg=a.leg, cv=cv, cv_error=cv_error, tests=tests, near_truth=near, stage1_passed=passed,
                  calibration={f"{s}{k}": dict(v, curve=v["curve"].tolist()) for (s, k), v in cal.items()},
                  templates=dict(grid=GRID.tolist(), table=table.tolist()))
    (a.root / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"cv_error {cv_error:.3f}; test estimates {[tests[l]['k'] for l in TEST]}; near truth {near}/6; stage 1 {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
