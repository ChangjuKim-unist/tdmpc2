"""Design 112 criterion L4 and the switch-log check. SWITCH.txt lines: NAME LEG SW03 SW06 (d112_trigger.py test). For each line the
original student log LOGS/NAME and the switch log SWLOGS/sw_NAME (same seed, unit, fault and start variation).
Check: every proprio row before the switch equals the original row (slot s03 up to SW03, or the whole s03 when the decision fell in
s06, then s06 up to SW06); any mismatch prints CHECK FAIL (the switch logs are then not the same trials and L4 is not measured).
L4: walking falls from the switch on (rows >= SW in the decided slot, plus every walking fall of s06 when the decision fell in s03),
mean per log <= 0.25 in every leg cell. Design 137: D137_CELLS = the expected number of leg cells (default 8 = 4 legs x 2 conditions;
a single-nuisance run has 4). Usage (simdist image): d112_switch_report.py LOGS SWLOGS SWITCH.txt"""
import os
import sys
from pathlib import Path

import numpy as np

LIMIT = 0.25


def load(d, s):
    with np.load(Path(d) / s / "observations.npz") as o:
        return o["proprio"], (o["fall_after"].astype(bool) & ~o["settling"].astype(bool))


def main():
    logs, sw, lines = Path(sys.argv[1]), Path(sys.argv[2]), [l.split() for l in open(sys.argv[3]) if l.strip()]
    cells, bad = {}, []
    for name, leg, s03, s06 in lines:
        s03, s06 = int(s03), int(s06)
        po, _ = load(logs / name, "s03")
        ps, fs = load(sw / f"sw_{name}", "s03")
        n = s03 if s03 >= 0 else len(po)
        if s03 < 0 and len(ps) != len(po) or not np.array_equal(po[:n], ps[:n]):
            bad.append(f"{name} s03")
        after = int(fs[s03:].sum()) if s03 >= 0 else 0
        p6o, _ = load(logs / name, "s06")
        p6s, f6 = load(sw / f"sw_{name}", "s06")
        if s06 > 0 and not np.array_equal(p6o[:s06], p6s[:s06]):
            bad.append(f"{name} s06")
        after += int(f6[max(s06, 0):].sum())
        cells.setdefault(tuple(name.split("_")[:2]), []).append(after)
    print("|다리 · 조건|바꾼 로그|바꾼 뒤 걷기 낙상 평균 [최대]|바꾼 뒤 낙상 없음|")
    print("|---|---:|---:|---:|")
    for k in sorted(cells):
        v = cells[k]
        print(f"|{k[0]} · {k[1]}|{len(v)}|{np.mean(v):.2f} [{max(v)}]|{np.mean([x == 0 for x in v]):.0%}|")
    print()
    if bad:
        print(f"CHECK FAIL {len(bad)}: {' '.join(bad[:10])}")
        return
    print(f"CHECK ok ({len(lines)} switch logs equal their student logs before the switch)")
    l4 = all(np.mean(v) <= LIMIT for v in cells.values()) and len(cells) == int(os.environ.get("D137_CELLS", "8"))  # design 137
    print(f"L4 {'만족' if l4 else '불만족'}")


if __name__ == "__main__":
    main()
