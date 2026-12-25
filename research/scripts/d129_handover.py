"""Design 129: where the walking falls after the switch happen. SWITCH.txt lines NAME LEG SW03 SW06 (d112_trigger.py test); switch logs
SWLOGS/sw_NAME. Rows from the switch on (s03 from SW03 then all of s06, or s06 from SW06), walking falls = fall_after and not
settling (as d112_switch_report.py). A hand-over fall is a walking fall within 10 control ticks (0.2 s) of the switch row. Per cell:
logs, walking falls after the switch, hand-over falls, median tilt (deg, projected gravity) at the switch row and the share of logs
with tilt >= 40 deg there. Last line: "HANDOVER SHARE x" = hand-over falls / all walking falls after the switch (rule 2 of design
129 uses x >= 0.5). Usage (simdist image): d129_handover.py SWLOGS SWITCH.txt"""
import sys
from pathlib import Path

import numpy as np

NEAR, STEEP = 10, 40.0


def main():
    sw, lines = Path(sys.argv[1]), [l.split() for l in open(sys.argv[2]) if l.strip()]
    cells = {}
    for name, leg, s03, s06 in lines:
        s03, s06 = int(s03), int(s06)
        parts = []
        for slot, start in (("s03", s03), ("s06", 0 if s03 >= 0 else max(s06, 0))):
            if start < 0:
                continue
            with np.load(sw / f"sw_{name}" / slot / "observations.npz") as z:
                parts.append((z["proprio"][start:], z["fall_after"][start:].astype(bool) & ~z["settling"][start:].astype(bool)))
        p = np.concatenate([x[0] for x in parts]); f = np.concatenate([x[1] for x in parts])
        idx = np.where(f)[0]
        t = float(np.degrees(np.arccos(np.clip(-p[0, 8], -1.0, 1.0))))
        c = cells.setdefault("_".join(name.split("_")[:2]), {"n": 0, "falls": 0, "near": 0, "tilt": []})
        c["n"] += 1; c["falls"] += len(idx); c["near"] += int(np.sum(idx < NEAR)); c["tilt"].append(t)
    print("|다리 · 조건|로그|바꾼 뒤 걷기 낙상|그중 넘기기 낙상 (0.2초 안)|바꿀 때 기울기 중앙값 (도)|바꿀 때 40도 이상|")
    print("|---|---:|---:|---:|---:|---:|")
    falls = near = 0
    for k in sorted(cells):
        c = cells[k]
        falls += c["falls"]; near += c["near"]
        print(f"|{k.replace('_', ' · ')}|{c['n']}|{c['falls']}|{c['near']}|{np.median(c['tilt']):.0f}|{np.mean(np.array(c['tilt']) >= STEEP):.0%}|")
    print()
    print(f"HANDOVER SHARE {near / falls if falls else 0.0:.2f} ({near} of {falls} walking falls after the switch within {NEAR} ticks of it)")


if __name__ == "__main__":
    main()
