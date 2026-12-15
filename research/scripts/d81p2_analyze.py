"""Design 81 pilot 2 analysis (unregistered): validation at the range's lower edge under the nuisance-DR centre (friction 0.7,
added mass 1.0 kg, no delay; seed offset 2000) against the test (0.37, original seeds) and retest (0.37, offset 1000) falls under the
design-66 nuisance. Usage: d81p2_analyze.py PILOT_ROOT"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
from d81p_analyze import SETS, spearman  # noqa: E402


def main():
    pilot = Path(sys.argv[1])
    rows, L = [], ["# 설계 81 파일럿 2 (등록 안 함): 시험 교란을 모르는 검증 (DR 가운데 교란, 범위 하한)", "",
                   "|학생 묶음|하한|시험 낙상|재시험 낙상|검증 2 낙상|검증 2 return|", "|---|---:|---:|---:|---:|---:|"]
    for p, lo, d in SETS:
        t, rt = R.rows_of(Path(d), "0.37", p, "n"), R.rows_of(pilot, "0.37", p, "n_s1000")
        v = R.rows_of(pilot, f"{lo:g}", p, "n_s2000")
        rows.append((R.falls(t), R.falls(rt), R.falls(v)))
        L.append(f"|{p}|{lo:.2f}|{R.falls(t)}|{R.falls(rt)}|{R.falls(v)}|{np.mean([r['ret'] for r in v]):.2f}|")
    a = np.array(rows)
    L += ["", f"Spearman (낙상): 시험 vs 검증 2 {spearman(a[:, 0], a[:, 2]):+.2f}, 재시험 vs 검증 2 {spearman(a[:, 1], a[:, 2]):+.2f}",
          "같은 참 크기 범위 (T, TA, TB) 검증 2 낙상: " + ", ".join(f"{SETS[i][0]} {int(a[i, 2])}" for i in range(3))]
    print("\n".join(L))


if __name__ == "__main__":
    main()
