"""Design 119: cost of the routing on fault-free sessions (recorded, not judged).
On a robot without a fault (cap 1.00), the fallback ensemble selected in stage A (D119_FALLBACK="LO HI PREFIX", default d95_k028 =
U(0.28, 0.38), walker R) against the nominal
ensemble of the same recipe (d119_k099, U(0.99, 1.00)), 4 seeds each, 6 units x the evaluation seeds of offset OFF, both conditions:
falls, mean first return, paired return difference fallback - nominal [95%], motion quality (d79_report.quality). Expected cost per
fault-free session = routed share (ROUTE_FREE line of stage_a.txt) x the return difference, and x the extra falls per 72 tests.
Usage (simdist image, from RUN/scripts): d119_cost.py RUN OFF STAGE_A.txt"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402

import os  # noqa: E402
FALLBACK = os.environ.get("D119_FALLBACK", "0.28 0.38 d95_k028").split()[2] + "_ens"  # stage-A selection of design 119
NOMINAL = "d119_k099_ens"  # U(0.99, 1.00); U(1.00, 1.00) fails the strict range check of d41_collect.py


def main():
    run, off = Path(sys.argv[1]), int(sys.argv[2])
    share = {}
    for line in open(sys.argv[3]):
        if line.startswith("ROUTE_FREE"):
            w = line.split()
            share = {w[1]: float(w[2]), w[3]: float(w[4])}
    assert set(share) == {"n", "0"}, share
    mean = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
    print("## 고장 없는 로봇 (상한 1.00)에서 대체 정책의 값 (적기만 함)")
    print("\n|조건|공칭 낙상 / return|대체 낙상 / return|대체 − 공칭 return [95%]|고장 없음 묶음이 대체로 가는 몫|기대 손실 (return · 72시험당 낙상)|")
    print("|---|---:|---:|---:|---:|---:|")
    Q = []
    for c in "n0":
        nom = R.rows_of(run, "1.00", NOMINAL, f"{c}_s{off}")
        fb = R.rows_of(run, "1.00", FALLBACK, f"{c}_s{off}")
        d = R.paired(fb, nom)
        ef = (R.falls(fb) - R.falls(nom)) * share[c]
        print(f"|{R.COND[c]}|{R.falls(nom)} / {mean(nom):.2f}|{R.falls(fb)} / {mean(fb):.2f}|{d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]|"
              f"{100 * share[c]:.1f}%|{d['mean'] * share[c]:+.3f} · {ef:+.2f}|")
        Q += [R.quality(f"공칭 · {c}", nom), R.quality(f"대체 · {c}", fb)]
    print("\n|정책 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print("\n".join(Q))


if __name__ == "__main__":
    main()
