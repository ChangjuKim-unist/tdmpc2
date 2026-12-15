"""Design 81 pilot analysis (unregistered). Per student set under the design-66 nuisances: falls (72 trials) and mean first
return at actual cap 0.37 with the original seeds (test, from designs 79-81), at 0.37 with new seeds (retest), and at the set's
range lower edge with the new seeds (validation, no knowledge of the true cap). Spearman rank correlations of falls across sets.
Usage: d81p_analyze.py PILOT_ROOT  (design roots mounted at /d79, /d80, /d81)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402

SETS = [("d79_t", 0.35, "/d79"), ("d81_ta", 0.35, "/d81"), ("d81_tb", 0.35, "/d81"), ("d79_o", 0.39, "/d79"),
        ("d79_b", 0.23, "/d79"), ("d79_e", 0.23, "/d79"), ("d80_c028", 0.26, "/d80"), ("d80_c035", 0.33, "/d80"),
        ("d80_c036", 0.34, "/d80"), ("d81_k028", 0.28, "/d81"), ("d81_k035", 0.35, "/d81"), ("d81_k036", 0.36, "/d81")]


def rank(x):
    x = np.asarray(x, float)
    order = x.argsort()
    r = np.empty(len(x))
    i = 0
    while i < len(x):  # average ranks for ties
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main():
    pilot = Path(sys.argv[1])
    rows, L = [], ["# 설계 81 파일럿 (등록 안 함): 교란 아래 낙상의 재현성과 참값 없는 검증", "",
                   "|학생 묶음|하한|시험 낙상 (0.37, 원래 seed)|재시험 낙상 (0.37, 새 seed)|검증 낙상 (하한, 새 seed)|"
                   "시험 return|재시험 return|검증 return|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p, lo, d in SETS:
        t = R.rows_of(Path(d), "0.37", p, "n")
        rt = R.rows_of(pilot, "0.37", p, "n_s1000")
        v = R.rows_of(pilot, f"{lo:g}" if f"{lo:g}" != "0.35" else "0.35", p, "n_s1000")
        m = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
        rows.append((R.falls(t), R.falls(rt), R.falls(v), m(t), m(rt), m(v)))
        L.append(f"|{p}|{lo:.2f}|{R.falls(t)}|{R.falls(rt)}|{R.falls(v)}|{m(t):.2f}|{m(rt):.2f}|{m(v):.2f}|")
    a = np.array(rows)
    sub = [i for i, s in enumerate(SETS) if s[0] != "d79_e"]
    L += ["", "Spearman 순위 상관 (낙상):",
          f"- 시험 vs 재시험: {spearman(a[:, 0], a[:, 1]):+.2f} (12묶음), {spearman(a[sub, 0], a[sub, 1]):+.2f} (E 제외 11묶음)",
          f"- 재시험 vs 검증: {spearman(a[:, 1], a[:, 2]):+.2f} (12묶음), {spearman(a[sub, 1], a[sub, 2]):+.2f} (E 제외)",
          f"- 시험 vs 검증: {spearman(a[:, 0], a[:, 2]):+.2f} (12묶음), {spearman(a[sub, 0], a[sub, 2]):+.2f} (E 제외)",
          "", "같은 참 크기 범위 U(0.35, 0.39) 안 (T, TA, TB): 낙상 시험 / 재시험 / 검증 = " +
          ", ".join(f"{SETS[i][0]} {int(a[i, 0])}/{int(a[i, 1])}/{int(a[i, 2])}" for i in range(3))]
    print("\n".join(L))


if __name__ == "__main__":
    main()
