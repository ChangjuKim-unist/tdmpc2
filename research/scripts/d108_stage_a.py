"""Design 108 criterion A (replication of the design-102 stage-A limits with seed-varied logs): with the class setting fixed in design
102 (ACCEPT 0.998, MARGIN 1.05, "none" only at the end of the walk) and the 10 s identification, over M random 6-log sets per group and
condition (rng 108): false alarm = share of fault-free sets not decided "none" (<= 1 % per condition); confusion = share of leg K_p 0
sets decided "cap" (<= 1 % per leg and condition). Reported, not judged: share of leg sets decided as the true leg, walking and
settling falls per log. The fast rule (d102_dev.Steps) is checked against d90_lib.Scores.decide on 200 random sets first.
Usage (simdist image): d108_stage_a.py SCORES_FREE.npz [M]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d90_lib import Scores  # noqa: E402
from d102_dev import Steps  # noqa: E402

SETTING = (0.998, 1.05, 10 ** 9)  # design 102 stage A
T, LIMIT = 10, 0.01
if __import__("os").environ.get("D108_SETTING"):  # design 111: "ACCEPT MARGIN MIN_NONE IDENT_SECONDS" (default unchanged)
    _a, _m, _n, _t = __import__("os").environ["D108_SETTING"].split()
    SETTING, T = (float(_a), float(_m), int(_n)), int(_t)
GROUPS = ("none", "legFL0", "legRR0")


def main():
    F = Scores(sys.argv[1])
    M = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    SF = Steps(F)

    def logs(prefix, cond):
        Lg = sorted(n for n in F.logs if n.startswith(f"{prefix}_{cond}_"))
        assert len(Lg) >= 12, (prefix, cond, len(Lg))
        return Lg

    rng = np.random.default_rng(7)
    agree = 0
    for _ in range(200):
        L6 = list(rng.choice(F.logs, 6, replace=False))
        agree += SF.decide(SF.run(L6, T), L.ACCEPT, L.MARGIN, L.MIN_NONE) == F.decide(L6, T, "A")[0]
    print(f"check: fast rule equals d90_lib decide in {agree} of 200 random sets")
    assert agree == 200

    print("\n|무리 · 조건|로그 수|로그당 걷기 낙상|로그당 정지 구간 낙상|로그당 걷는 시간 (초)|")
    print("|---|---:|---:|---:|---:|")
    for g in GROUPS:
        for c in "n0":
            fl = [F.falls([n], T) for n in logs(g, c)]
            print(f"|{g} · {c}|{len(fl)}|{np.mean([x[0] for x in fl]):.1f}|{np.mean([x[1] for x in fl]):.1f}|{np.mean([x[2] for x in fl]):.0f}|")

    rng = np.random.default_rng(108)
    out = {}
    for g in GROUPS:
        for c in "n0":
            Lg = logs(g, c)
            v = [SF.decide(SF.run(list(rng.choice(Lg, 6, replace=False)), T), *SETTING) for _ in range(M)]
            out[(g, c)] = {k: v.count(k) / M for k in set(v)}
    fa = {c: 1 - out[("none", c)].get("none", 0.0) for c in "n0"}
    cf = {(g, c): out[(g, c)].get("cap", 0.0) for g in GROUPS[1:] for c in "n0"}
    mn = "고장 없음은 끝에서만" if SETTING[2] >= 10 ** 9 else f"고장 없음 최소 {SETTING[2]}틱"
    print(f"\n판정 설정 ACCEPT {SETTING[0]} · MARGIN {SETTING[1]} · {mn}, 식별 {T}초, 무작위 6개 묶음 {M}개")
    print("\n|무엇을 재나|교란|교란 없음|한도|")
    print("|---|---:|---:|---:|")
    print(f"|오경보 (고장 없음 묶음을 고장으로 판정)|{100 * fa['n']:.1f}%|{100 * fa['0']:.1f}%|1%|")
    for g in GROUPS[1:]:
        print(f"|{g[3:5]} K_p 0 묶음을 상한으로 판정|{100 * cf[(g, 'n')]:.1f}%|{100 * cf[(g, '0')]:.1f}%|1%|")
    print("\n적기만 함 · 판정 분포")
    for (g, c), d in sorted(out.items()):
        print(f"{g} · {c}: " + ", ".join(f"{k} {100 * x:.0f}%" for k, x in sorted(d.items(), key=lambda kv: -kv[1])))
    ok = max(fa.values()) <= LIMIT and max(cf.values()) <= LIMIT
    print(f"\nA {'met' if ok else 'not met'}")


if __name__ == "__main__":
    main()
