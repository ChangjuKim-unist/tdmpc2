"""Design 134 (registered) stand check: are the stand-interval falls (falls during the zero-action holds after every reset, outside S)
a test-procedure artifact or a collapse the robot would also have when told to stand still? Logs ROOT/{stand30_n,stand30_0,stand100_n}_*
(student walker, plain reset, SPEEDS 0 0: after each 25-tick zero-action hold the policy controls with command 0). From each slot's
observations.npz (settling = zero-action hold, fall_after = a fall ends the tick): falls in holds and falls while the policy stands,
per log; share of slots whose first hold (from the spawn pose) ends in a fall; policy standing seconds per log.
Rule (registered): at cap 0.30 with nuisance, policy-stand falls <= 0.25 per log -> "artifact" (the zero-action default-pose hold
cannot carry the robot, the policy can; a deployed protocol stands with the policy), else "real" (a safety cost of the protocol).
Usage (simdist image): d134_stand.py ROOT"""
import glob
import sys
from pathlib import Path

import numpy as np

GROUPS = ("stand30_n", "stand30_0", "stand100_n")
LIMIT = 0.25


def main():
    root = Path(sys.argv[1])
    print("|칸 (상한 · 조건)|로그|로그당 정지 구간 (행동 0) 낙상|로그당 정책 서기 낙상|첫 정지 구간이 낙상으로 끝난 칸|로그당 정책 서기 시간 (초)|")
    print("|---|---:|---:|---:|---:|---:|")
    res = {}
    for g in GROUPS:
        n, hold, pol, first, slots, secs = 0, 0, 0, 0, 0, 0.0
        for d in sorted(glob.glob(str(root / f"{g}_*"))):
            if not (Path(d) / "finished.txt").exists():
                continue
            n += 1
            for s in ("s03", "s06"):
                z = np.load(Path(d) / s / "observations.npz")
                S, F = z["settling"].astype(bool), z["fall_after"].astype(bool)
                hold += int((F & S).sum())
                pol += int((F & ~S).sum())
                secs += float((~S).sum()) / 50
                slots += 1
                j = int(np.argmin(S)) if (~S).any() else len(S)  # end of the first hold
                first += int(F[:j].any())
        res[g] = (pol / max(n, 1), hold / max(n, 1))
        print(f"|{g}|{n}|{hold / max(n, 1):.1f}|{pol / max(n, 1):.2f}|{first} / {slots}|{secs / max(n, 1):.0f}|")
    p, h = res["stand30_n"]
    verdict = "artifact" if p <= LIMIT else "real"
    print(f"\nSTAND {verdict} (0.30 · n: policy-stand falls per log {p:.2f}, limit {LIMIT}; zero-action hold falls per log {h:.1f})")


if __name__ == "__main__":
    main()
