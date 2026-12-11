"""Design 64 stage 1: read the uniform K_p scale by matching the frozen-model loss curve of the uniform family (candidates
ALL x 0.2, 0.35, 0.5, 0.75 over the nominal candidate) to templates from simulation logs with known uniform scale
(design-46/55 E1 curve matching). Writes logs/test_LOG/estimate.json (calibrated; the d64_grid result is kept as
d64_estimate.json) and calibration.json in the run root, and prints the stage-1 verdict."""
import argparse
import json
from pathlib import Path

import numpy as np

KS = (0.2, 0.35, 0.5, 0.75)                 # uniform-family candidates (d64_grid)
TRUE = (0.2, 0.35, 0.5, 0.75, 1.0)          # calibration truths
SETS = {"A": (641, 642, 643, 644, 645), "B": (651, 652, 653, 654, 655)}
GRID = np.round(np.arange(0.2, 1.0001, 0.05), 2)


def curve(estimate):
    c = [tuple(x) for x in estimate["candidates"]]
    t = np.asarray(estimate["pooled_train_loss"])
    return np.log(np.array([t[c.index(("ALL", k))] for k in KS]) / t[c.index(("nominal", 1.0))])


def templates(curves):
    mean = np.array([np.mean(curves[k], axis=0) for k in TRUE])
    return np.stack([np.interp(GRID, TRUE, mean[:, j]) for j in range(len(KS))], axis=1)


def read(table, f):
    return float(GRID[int(np.argmin(((table - f) ** 2).sum(1)))])


def calibration_name(k, seed):
    return f"calib_ALL{round(100 * k):03d}_{seed}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--truth", type=float, required=True, help="true uniform scale of the test logs (for the verdict only)")
    p.add_argument("--logs", type=int, nargs=6, required=True)
    a = p.parse_args()
    logs = a.root / "logs"
    cal = {}
    for s, seeds in SETS.items():
        for k, seed in zip(TRUE, seeds):
            e = json.loads((logs / calibration_name(k, seed) / "estimate.json").read_text())
            cal[(s, k)] = dict(seed=seed, curve=curve(e), argmin=(e["estimated_leg"], e["estimated_k"]),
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
    for log in a.logs:
        folder = logs / f"test_{log}"
        raw = folder / "d64_estimate.json"
        if not raw.exists():
            (folder / "estimate.json").replace(raw)
        e = json.loads(raw.read_text())
        family = "ALL" if e["estimated_leg"] == "ALL" else ("nominal" if e["estimated_leg"] == "nominal" else "leg")
        out = dict(e, d64_estimated_leg=e["estimated_leg"], d64_estimated_k=e["estimated_k"], method="design 64 E1 (uniform family)")
        if family == "ALL":
            out["estimated_k"] = read(table, curve(e))
            out["calibrated_curve"] = curve(e).tolist()
        tests[log] = dict(family=family, leg=e["estimated_leg"], k=out["estimated_k"], d64_k=e["estimated_k"], accepted=e["accepted"],
                          heldout_ratio=e["heldout_ratio"])
        tmp = folder / "estimate.partial"
        tmp.write_text(json.dumps(out, indent=2) + "\n")
        tmp.replace(folder / "estimate.json")
    good = sum(t["family"] == "ALL" and t["accepted"] and abs(t["k"] - a.truth) <= 0.1 + 1e-9 for t in tests.values())
    nominal_rejected = sum(not cal[(s, 1.0)]["accepted"] for s in SETS)
    passed = bool(cv_error <= 0.075 and good >= 5)
    result = dict(cv=cv, cv_error=cv_error, tests=tests, good=good, nominal_calibration_rejected=nominal_rejected, truth=a.truth,
                  stage1_passed=passed, calibration={f"{s}{k}": dict(v, curve=v["curve"].tolist()) for (s, k), v in cal.items()},
                  templates=dict(grid=GRID.tolist(), table=table.tolist()))
    (a.root / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"cv_error {cv_error:.3f}; tests {[(tests[l]['leg'], tests[l]['k'], tests[l]['accepted']) for l in a.logs]}; "
          f"good {good}/6; nominal calibration logs rejected {nominal_rejected}/2; stage 1 {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
