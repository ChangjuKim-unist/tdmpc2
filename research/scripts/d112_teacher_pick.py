"""Design 112 stage A: pick one per-leg teacher (design 107, PPO seeds p1-p4) per leg from development teacher logs at 0.9/1.2 m/s.
Logs DIR/t{LEG}0_{cond}_{seed} (teacher p = 1 + seed % 4, as design 107): the design-107 gate logs for FL and RR and the
design-112 development logs for FR and RL. Rule: per leg, the teacher with the fewest walking falls over its logs (both conditions,
both speeds); ties -> the lower p. Prints a table and "TEACHER LEG pK" lines. Usage (simdist image): d112_teacher_pick.py DIR..."""
import sys
from pathlib import Path

import numpy as np

LEGS = ("FR", "FL", "RR", "RL")


def walking_falls(d):
    n = 0
    for s in ("s03", "s06"):
        with np.load(d / s / "observations.npz") as o:
            n += int((o["fall_after"].astype(bool) & ~o["settling"].astype(bool)).sum())
    return n


def main():
    falls = {}
    for root in sys.argv[1:]:
        for d in sorted(Path(root).glob("t??0_[n0]_*")):
            if not (d / "finished.txt").exists():
                continue
            leg, cond, seed = d.name[1:3], d.name.split("_")[1], int(d.name.split("_")[2])
            falls.setdefault(leg, {}).setdefault(1 + seed % 4, []).append((cond, walking_falls(d)))
    print("|다리|선생|로그 (교란 · 없음)|걷기 낙상 합|")
    print("|---|---|---:|---:|")
    for leg in LEGS:
        assert leg in falls and sorted(falls[leg]) == [1, 2, 3, 4], (leg, sorted(falls.get(leg, {})))
        for p in sorted(falls[leg]):
            v = falls[leg][p]
            print(f"|{leg}|p{p}|{sum(c == 'n' for c, _ in v)} · {sum(c == '0' for c, _ in v)}|{sum(x for _, x in v)}|")
    for leg in LEGS:
        p = min(sorted(falls[leg]), key=lambda q: sum(x for _, x in falls[leg][q]))
        print(f"TEACHER {leg} p{p}")


if __name__ == "__main__":
    main()
