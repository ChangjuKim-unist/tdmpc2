"""Design 124 stage A: the nuisance-matched lowest-cap specialists on development tests (the design-117 evaluation seeds, offset OFF).
H = U(0.28, 0.32) with the heavy-nuisance DR (d124_h030_ens, design-124 run); L = U(0.28, 0.32) design-98 recipe (d122_t030_ens, tested
in the design-122 run). P = the design-117 true-size ensembles. Per cell (0.30, 0.33, 0.36, 0.43 x n, 0) design-89 non-inferiority
(d89_report.noninf). Rule: GO if H is non-inferior at 0.30 n and L is non-inferior at 0.30 0 (the cells where each one is used for a
true 0.30 session); else STOP. Prints the table and "STAGE_A GO" or "STAGE_A STOP".
Design 126: D124_H = the H prefix (default d124_h030), tested in the run given as D124_RUN.
Usage (simdist image, from scripts/): d124_select.py D117_RUN D122_RUN D124_RUN OFF"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402

CAPS = ("0.30", "0.33", "0.36", "0.43")


def main():
    d17, d22, d24, off = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    refs = dict(l.split() for l in (d17 / "refs.txt").read_text().splitlines())
    mean = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
    print("|상한 · 조건|P 낙상 / return|H U(0.28, 0.32) 무거운 교란 DR|L U(0.28, 0.32) 설계 98 학습법|")
    print("|---|---:|---:|---:|")
    ok = {}
    for cap in CAPS:
        for c in "n0":
            p = R.rows_of(d17, cap, refs[cap] + "_ens3", f"{c}_s{off}")
            cells = []
            for name, root, pre in (("H", d24, os.environ.get("D124_H", "d124_h030")), ("L", d22, "d122_t030")):
                x = R.rows_of(root, cap, pre + "_ens", f"{c}_s{off}")
                r = N.noninf(x, p)
                ok[(name, cap, c)] = r["ok"]
                cells.append(f"{R.falls(x)} / {mean(x):.2f} · {r['lb1']:+.2f} (−{r['ret_margin']:.2f}) · {'예' if r['ok'] else '아니오'}")
            print(f"|{cap} · {c}|{R.falls(p)} / {mean(p):.2f}|{cells[0]}|{cells[1]}|")
    go = ok[("H", "0.30", "n")] and ok[("L", "0.30", "0")]
    print(f"\nH 0.30 · n {'만족' if ok[('H', '0.30', 'n')] else '불만족'} · L 0.30 · 0 {'만족' if ok[('L', '0.30', '0')] else '불만족'} · "
          f"비열등 칸 H {sum(v for k, v in ok.items() if k[0] == 'H')}/8, L {sum(v for k, v in ok.items() if k[0] == 'L')}/8")
    print(f"STAGE_A {'GO' if go else 'STOP'}")


if __name__ == "__main__":
    main()
