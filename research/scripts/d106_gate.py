"""Design 106 gate: does the leg teacher walk with one leg at K_p 0 at the identification speeds? Teacher logs PREFIX{FL0,RR0}_{n,0}_SEED
(12 per cell, the design-104 seeds) under ROOT, each with two walking slots (s03 = first speed, s06 = second speed, 10 s each).
Per cell and slot: mean walking falls per log (summary.json active_falls), settling falls (falls - active_falls) and the mean
forward body velocity over walking ticks (proprio column 0 where settling is false). A slot passes when its mean walking falls
per log is <= 0.25 in all four cells. Prints a table and the line "GATE s03 ok|fail s06 ok|fail". Usage: d106_gate.py ROOT PREFIX"""
import json
import sys
from pathlib import Path

import numpy as np

CELLS = [(leg, c) for leg in ("FL0", "RR0") for c in "n0"]


def slot(folder, s):
    summary = json.loads((folder / s / "summary.json").read_text())
    z = np.load(folder / s / "observations.npz")
    return int(summary["active_falls"]), int(summary["falls"]) - int(summary["active_falls"]), float(z["proprio"][~z["settling"], 0].mean())


def main():
    root, prefix = Path(sys.argv[1]), sys.argv[2]
    ok = {"s03": True, "s06": True}
    speeds = set()
    print("|칸 · 조건|로그|첫 속도: 걷기 낙상/로그 [최대]|안정화 낙상/로그|전진 속도|둘째 속도: 걷기 낙상/로그 [최대]|안정화 낙상/로그|전진 속도|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for leg, c in CELLS:
        logs = sorted(root.glob(f"{prefix}{leg}_{c}_*"))
        assert len(logs) == 12 and all((f / "finished.txt").is_file() for f in logs), (leg, c, len(logs))
        for f in logs:
            speeds.add(tuple((f / "truth.txt").read_text().split()[-2:]))
        row = [f"|{leg} · {c}|{len(logs)}"]
        for s in ("s03", "s06"):
            v = np.array([slot(f, s) for f in logs], float)
            ok[s] &= bool(v[:, 0].mean() <= 0.25)
            row.append(f"{v[:, 0].mean():.2f} [{int(v[:, 0].max())}]|{v[:, 1].mean():.2f}|{v[:, 2].mean():.3f}")
        print("|".join(row) + "|")
    assert len(speeds) == 1, speeds
    print(f"\nspeeds {' '.join(speeds.pop())}")
    print(f"GATE s03 {'ok' if ok['s03'] else 'fail'} s06 {'ok' if ok['s06'] else 'fail'}")


if __name__ == "__main__":
    main()
