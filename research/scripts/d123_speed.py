"""Design 123 (recorded, not judged): what the slow hand-over gives up. For two switch-log arms OLD and NEW of SWITCH.txt (NAME LEG SW03
SW06, d112_trigger.py test) and the walking rows from the switch on (as d118_quality.py switch mode: s03 rows >= SW03 when SW03 >= 0,
s06 rows >= max(SW06, 0)), per leg and condition: mean forward speed v_x (proprio 0, m/s) and mean forward command (commands 0, m/s)
in each arm. Labels from D118_OLD / D118_NEW. Usage (simdist image): d123_speed.py SW_OLD SW_NEW SWITCH.txt"""
import os
import sys
from pathlib import Path

import numpy as np

OLD, NEW = os.environ.get("D118_OLD", "120"), os.environ.get("D118_NEW", "123")


def rows(d, s, start):
    with np.load(Path(d) / s / "observations.npz") as o:
        p, c = o["proprio"], o["commands"]
        walk = ~o["settling"].astype(bool)
    keep = np.zeros(len(p), bool)
    keep[max(start, 0):] = True
    w = walk & keep
    return p[w, 0], c[w, 0]


def main():
    cells = {}
    for line in open(sys.argv[3]):
        if not line.strip():
            continue
        name, leg, s03, s06 = line.split()
        s03, s06 = int(s03), int(s06)
        k = tuple(name.split("_")[:2])
        for arm, root in ((0, sys.argv[1]), (1, sys.argv[2])):
            d = Path(root) / f"sw_{name}"
            parts = [rows(d, "s06", max(s06, 0))] + ([rows(d, "s03", s03)] if s03 >= 0 else [])
            v = np.concatenate([x[0] for x in parts]); c = np.concatenate([x[1] for x in parts])
            cells.setdefault(k, ([], []))[arm].append((v, c))
    print(f"|다리 · 조건|바꾼 뒤 전진 속도 (m/s): 설계 {OLD} → 설계 {NEW}|바꾼 뒤 전진 명령 (m/s): {OLD} → {NEW}|")
    print("|---|---:|---:|")
    for k in sorted(cells):
        m = [(np.concatenate([v for v, _ in a]).mean(), np.concatenate([c for _, c in a]).mean()) for a in cells[k]]
        print(f"|{k[0]} · {k[1]}|{m[0][0]:.2f} → {m[1][0]:.2f}|{m[0][1]:.2f} → {m[1][1]:.2f}|")


if __name__ == "__main__":
    main()
