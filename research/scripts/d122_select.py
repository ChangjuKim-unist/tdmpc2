"""Design 122 stage A (worst-hypothesis fallback): d119_select.py with F2 replaced by L = the lowest-cap specialist U(0.28, 0.32)
(the true-size 0.30 recipe of design 98, d93_slotjob.sh, PPO seeds 4-7 so that it is not P's own students; d122_t030_ens, tested in the
design-122 run on the same seeds). Same rule; tie -> F1. Usage (simdist image, from scripts/): d122_select.py D117_RUN D122_RUN OFF
Design 121 stage A: d119_select.py with F2 replaced by F3 = cap U(0.28, 0.38) mixed 50/50 with an all-joint K_p scale U(0.30, 0.80)
at the nominal cap (d121_ka_ens, d105 recipe with D105_LEGS=ALL, tested in the design-121 run on the same seeds). Same rule; tie -> F1.
Usage (simdist image, from scripts/): d121_select.py D117_RUN D121_RUN OFF
Design 119 stage A: pick the fallback policy on development tests (the design-117 evaluation seeds, offset OFF).
Candidates: F1 = fixed U(0.28, 0.38) (d95_k028_ens, tested in the design-117 run) and F2 = U(0.25, 0.35) (d119_k025_ens, same recipe,
tested in the design-119 run on the same seeds). P = the design-117 true-size ensembles (refs.txt of the design-117 run).
Per candidate and cap x condition (0.30, 0.33, 0.36, 0.43 x n, 0): design-89 non-inferiority to P (d89_report.noninf: falls <=
falls_P + max(5, ceil(0.25 falls_P)), one-sided 95% lower bound of return - P >= -10% of P's mean return).
Rule: a candidate is eligible if it is non-inferior at 0.30 n and 0.30 0 (where routing to the fallback happened in designs 108 and
117). Among eligible candidates the one non-inferior in more of the 8 cells; tie -> F1 (no new policy). None eligible -> NONE.
Prints the table and "SELECTED_FALLBACK LO HI PREFIX" or "SELECTED_FALLBACK NONE".
Usage (simdist image, from scripts/): d119_select.py D117_RUN D119_RUN OFF"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402

CAPS = ("0.30", "0.33", "0.36", "0.43")
CANDS = (("F1", 0.28, 0.38, "d95_k028", 0), ("L", 0.28, 0.32, "d122_t030", 1))  # last field: 0 = design-117 run, 1 = design-122 run


def main():
    roots, off = (Path(sys.argv[1]), Path(sys.argv[2])), int(sys.argv[3])
    refs = dict(l.split() for l in (roots[0] / "refs.txt").read_text().splitlines())
    mean = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
    print("|상한 · 조건|P 낙상 / return|F1 U(0.28, 0.38) 낙상 / return · 하한 (허용) · 비열등|L U(0.28, 0.32) 낙상 / return · 하한 (허용) · 비열등|")
    print("|---|---:|---:|---:|")
    ok = {c[0]: {} for c in CANDS}
    for cap in CAPS:
        for c in "n0":
            p = R.rows_of(roots[0], cap, refs[cap] + "_ens3", f"{c}_s{off}")
            cells = []
            for name, lo, hi, pre, w in CANDS:
                x = R.rows_of(roots[w], cap, pre + "_ens", f"{c}_s{off}")
                r = N.noninf(x, p)
                ok[name][(cap, c)] = r["ok"]
                cells.append(f"{R.falls(x)} / {mean(x):.2f} · {r['lb1']:+.2f} (−{r['ret_margin']:.2f}) · {'예' if r['ok'] else '아니오'}")
            print(f"|{cap} · {c}|{R.falls(p)} / {mean(p):.2f}|{cells[0]}|{cells[1]}|")
    elig = {k: v[("0.30", "n")] and v[("0.30", "0")] for k, v in ok.items()}
    count = {k: sum(v.values()) for k, v in ok.items()}
    print("\n" + " · ".join(f"{k}: 0.30 두 칸 {'만족' if elig[k] else '불만족'}, 비열등 {count[k]}/8칸" for k in ok))
    pick = [c for c in CANDS if elig[c[0]]]
    if not pick:
        print("SELECTED_FALLBACK NONE")
        return
    best = max(pick, key=lambda c: (count[c[0]], -CANDS.index(c)))
    print(f"SELECTED_FALLBACK {best[1]:.2f} {best[2]:.2f} {best[3]}")


if __name__ == "__main__":
    main()
