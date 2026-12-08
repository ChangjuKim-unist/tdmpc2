"""Design 46: choose and fit the simulation-calibrated cap estimator on the calibration logs only,
then estimate the test logs.

Calibration logs: logs/cal_{cap*100:03d}_{seed}/ with truth.txt; test logs: logs/test_{id}/.
E1 curve matching and E2 isotonic calibration of the extended argmin are compared by two-fold
cross-validation across the seed sets A (501-511) and B (601-611)."""
import argparse
import json
from pathlib import Path

import numpy as np

CAPS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 1.00)
FINE = np.round(np.arange(0.30, 1.0001, 0.01), 2)
CLIP = 0.7


def load(folder):
    e = json.loads((folder / "estimate.json").read_text())
    return dict(name=folder.name, curve=np.log(np.asarray(e["ratio_curve"])), argmin=float(e["extended_argmin"]),
                design36=float(e["estimated_alpha"]), heldout_ratio=float(e["heldout_ratio"]))


def fit_e1(logs):
    caps = sorted({c for c in (l["truth"] for l in logs)})
    templates = np.array([np.mean([l["curve"] for l in logs if l["truth"] == c], axis=0) for c in caps])
    fine = np.array([[np.interp(f, caps, templates[:, j]) for j in range(templates.shape[1])] for f in FINE])
    return lambda curve: float(FINE[int(np.argmin(((fine - curve) ** 2).sum(1)))])


def pav(x, y):
    order = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x)[order], np.asarray(y, float)[order]
    blocks = [[ys[i], 1.0, [xs[i]]] for i in range(len(xs))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks.pop(i + 1)
            a[0] = (a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]); a[1] += b[1]; a[2] += b[2]
            i = max(i - 1, 0)
        else:
            i += 1
    knots_x, knots_y = [], []
    for value, _, members in blocks:
        for m in sorted(set(members)):
            knots_x.append(m); knots_y.append(value)
    # Identical x in different blocks cannot occur after pooling ties; average defensively.
    ux = sorted(set(knots_x))
    uy = [np.mean([vy for vx, vy in zip(knots_x, knots_y) if vx == u]) for u in ux]
    return np.array(ux), np.maximum.accumulate(np.array(uy))


def fit_e2(logs):
    ux, uy = pav([l["argmin"] for l in logs], [l["truth"] for l in logs])
    return lambda argmin: float(np.interp(argmin, ux, uy))


def error(est, truth):
    return abs(min(est, CLIP) - min(truth, CLIP))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cal, test = [], []
    for folder in sorted(args.logs.iterdir()):
        if folder.name.startswith("cal_"):
            entry = load(folder)
            truth, seed = (folder / "truth.txt").read_text().split()
            entry.update(truth=round(float(truth), 2), seed=int(seed), fold="A" if int(seed) < 600 else "B")
            cal.append(entry)
        elif folder.name.startswith("test_"):
            test.append(load(folder))
    assert sorted({l["truth"] for l in cal}) == list(CAPS) and len(cal) == 2 * len(CAPS), [l["name"] for l in cal]
    assert len(test) == 6, [l["name"] for l in test]
    cv = {"E0": [], "E1": [], "E2": []}
    for held in ("A", "B"):
        train = [l for l in cal if l["fold"] != held]
        e1, e2 = fit_e1(train), fit_e2(train)
        for l in (l for l in cal if l["fold"] == held):
            cv["E0"].append(dict(name=l["name"], truth=l["truth"], estimate=l["argmin"]))
            cv["E1"].append(dict(name=l["name"], truth=l["truth"], estimate=e1(l["curve"])))
            cv["E2"].append(dict(name=l["name"], truth=l["truth"], estimate=e2(l["argmin"])))
    score = {k: float(np.mean([error(r["estimate"], r["truth"]) for r in v])) for k, v in cv.items()}
    chosen = "E1" if score["E1"] <= score["E2"] else "E2"
    e1, e2 = fit_e1(cal), fit_e2(cal)
    rows = []
    for l in test:
        est = {"E0": l["argmin"], "E1": e1(l["curve"]), "E2": e2(l["argmin"])}
        value = est[chosen]
        rows.append(dict(name=l["name"], estimates=est, estimate=value, retrain_cap=round(np.floor(value / 0.05 + 0.5 + 1e-9) * 0.05, 2),
                         design36_estimate=l["design36"], heldout_ratio=l["heldout_ratio"], accepted=l["heldout_ratio"] < 1.0))
    inside = sum(0.35 - 1e-9 <= r["estimate"] <= 0.45 + 1e-9 for r in rows)
    result = dict(cv_error=score, chosen=chosen, cv=cv, test=rows, inside_035_045=inside,
                  stage1_passed=bool(score[chosen] <= 0.05 + 1e-12 and inside >= 5),
                  calibration=[dict(name=l["name"], truth=l["truth"], argmin=l["argmin"], curve=np.exp(l["curve"]).tolist()) for l in cal])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(cv_error=score, chosen=chosen, test=[(r["name"], r["estimate"], r["retrain_cap"], r["accepted"]) for r in rows],
                          inside=inside, stage1_passed=result["stage1_passed"])))


if __name__ == "__main__":
    main()
