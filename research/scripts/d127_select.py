"""Design 127 stage A: the guarded fallback G (F1 = fixed U(0.28, 0.38) until the first test with a walking fall, then L = U(0.28,
0.32); built by d127_guard.py from the design-117 F1 tests and the design-122 L tests) on development tests (the design-117
evaluation seeds, offset OFF). P = the design-117 true-size ensembles. Per cell (0.30, 0.33, 0.36, 0.43 x n, 0) design-89
non-inferiority (d89_report.noninf) of G, with F1 and L for reference. Rule: GO if G is non-inferior at 0.30 n and at 0.30 0 (the cells
where G is used for a true 0.30 session); else STOP. Prints the table and "STAGE_A GO" or "STAGE_A STOP".
Design 128: D127_G = the G prefix (default d127_g), built in the run given as D127_RUN.
Usage (simdist image, from scripts/): d127_select.py D117_RUN D122_RUN D127_RUN OFF"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402

CAPS = ("0.30", "0.33", "0.36", "0.43")


def main():
    d17, d22, d27, off = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    refs = dict(l.split() for l in (d17 / "refs.txt").read_text().splitlines())
    mean = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
    print("|상한 · 조건|P 낙상 / return|G (F1 → 첫 낙상 뒤 L) 낙상 / return · 하한 (허용) · 비열등|F1 U(0.28, 0.38)|L U(0.28, 0.32)|")
    print("|---|---:|---:|---:|---:|")
    ok = {}
    for cap in CAPS:
        for c in "n0":
            p = R.rows_of(d17, cap, refs[cap] + "_ens3", f"{c}_s{off}")
            cells = []
            for name, root, pre in (("G", d27, os.environ.get("D127_G", "d127_g")), ("F1", d17, "d95_k028"), ("L", d22, "d122_t030")):
                x = R.rows_of(root, cap, pre + "_ens", f"{c}_s{off}")
                r = N.noninf(x, p)
                ok[(name, cap, c)] = r["ok"]
                cells.append(f"{R.falls(x)} / {mean(x):.2f} · {r['lb1']:+.2f} (−{r['ret_margin']:.2f}) · {'예' if r['ok'] else '아니오'}")
            print(f"|{cap} · {c}|{R.falls(p)} / {mean(p):.2f}|{cells[0]}|{cells[1]}|{cells[2]}|")
    go = ok[("G", "0.30", "n")] and ok[("G", "0.30", "0")]
    cnt = lambda w: sum(v for k, v in ok.items() if k[0] == w)  # noqa: E731
    print(f"\nG 0.30 · n {'만족' if ok[('G', '0.30', 'n')] else '불만족'} · G 0.30 · 0 {'만족' if ok[('G', '0.30', '0')] else '불만족'} · "
          f"비열등 칸 G {cnt('G')}/8, F1 {cnt('F1')}/8, L {cnt('L')}/8")
    print(f"STAGE_A {'GO' if go else 'STOP'}")


if __name__ == "__main__":
    main()
