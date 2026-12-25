"""Design 119 criteria A and C (stage B, fresh logs). A exactly as d116_stage_a.py (same sets, rng 108 / 116). C (design 119 routing):
route of a set = "none" if the first set says none, "cap" if both sets say cap, else "fallback" (fixed low-cap policy);
  C = share of fault-free sets routed to anything but "none" (<= 1 % per condition); reported: route shares of every group and
  condition, and the line "ROUTE_FREE n X 0 Y" (fault-free shares, for d119_cost.py).
Below, the design-116 description of A:
Design 116 criterion A (stage B, fresh logs): d108_stage_a.py with the confirmation walk (rule C) of design 116.
Class setting and identification length from D108_SETTING="ACCEPT MARGIN MIN_NONE IDENT_SECONDS". Over M random 6-log first sets per
group and condition (rng 108, as d108_stage_a.py), each with a disjoint second set from the rest of the same group (rng 116):
a first-set "cap" stays "cap" only if the second set also says "cap", otherwise "none"; other first-set classes are kept.
  false alarm = share of fault-free sets whose confirmed class is not "none" (<= 1 % per condition);
  confusion   = share of leg K_p 0 sets whose confirmed class is "cap" (<= 1 % per leg and condition).
Reported, not judged: first-set-only numbers, the share of sets that walk the second set, falls per log. Prints "A met" or "A not met".
Design 130: D130_CONFIRM_S03=1 (default empty = off) decides every second set from its s03 slots (0.9 m/s) only, as the design-130
confirmation walk; first sets keep both slots.
Design 132: with D132_VOTE = k (d90_lib.VOTE) every first-set decision applies the per-log vote of d90_lib.Scores.decide_first:
a fault class stands only if at least k of the 6 logs, each decided alone (same setting), decide some fault; else "none". Second sets
(confirmation) are decided without the vote, as in d116_identify.py. Reported, not judged: share of sets whose first-set decision the
vote changed. The check line compares the voted fast rule with Scores.decide_first. Usage (simdist image): d119_stage_a.py FREE.npz [M]"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d90_lib import Scores  # noqa: E402
from d102_dev import Steps  # noqa: E402

a_, m_, n_, t_ = os.environ["D108_SETTING"].split()
SETTING, T = (float(a_), float(m_), int(n_)), int(t_)
LIMIT = 0.01
CONF_SLOTS = ("s03",) if os.environ.get("D130_CONFIRM_S03", "") == "1" else ("s03", "s06")  # design 130
GROUPS = ("none", "legFL0", "legRR0")


def main():
    F = Scores(sys.argv[1])
    M = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    SF = Steps(F)
    single = {}

    def dec(names, setting, slots=("s03", "s06")):
        """First-set fast rule with the design-132 per-log vote (off when L.VOTE == 0); returns (decision, decision without vote)."""
        d = SF.decide(SF.run(names, T, slots), *setting)
        if L.VOTE and d != "none":
            k = 0
            for n in names:
                key = (n, slots, setting)
                if key not in single:
                    single[key] = SF.decide(SF.run([n], T, slots), *setting)
                k += single[key] != "none"
            if k < L.VOTE:
                return "none", d
        return d, d

    def logs(prefix, cond):
        Lg = sorted(n for n in F.logs if n.startswith(f"{prefix}_{cond}_"))
        assert len(Lg) >= 12, (prefix, cond, len(Lg))
        return Lg

    rng = np.random.default_rng(7)
    agree = 0
    for _ in range(200):
        L6 = list(rng.choice(F.logs, 6, replace=False))
        agree += dec(L6, (L.ACCEPT, L.MARGIN, L.MIN_NONE))[0] == F.decide_first(L6, T, "A")[0]
    print(f"check: fast rule equals d90_lib decide in {agree} of 200 random sets")
    assert agree == 200

    print("\n|무리 · 조건|로그 수|로그당 걷기 낙상|로그당 정지 구간 낙상|로그당 걷는 시간 (초)|")
    print("|---|---:|---:|---:|---:|")
    for g in GROUPS:
        for c in "n0":
            fl = [F.falls([n], T) for n in logs(g, c)]
            print(f"|{g} · {c}|{len(fl)}|{np.mean([x[0] for x in fl]):.1f}|{np.mean([x[1] for x in fl]):.1f}|{np.mean([x[2] for x in fl]):.0f}|")

    rng, rng2 = np.random.default_rng(108), np.random.default_rng(116)
    first, final, changed = {}, {}, {}
    for g in GROUPS:
        for c in "n0":
            Lg = logs(g, c)
            d1, d2, ch = [], [], 0
            for _ in range(M):
                L6 = list(rng.choice(Lg, 6, replace=False))
                S6 = list(rng2.choice([n for n in Lg if n not in L6], 6, replace=False))
                v, raw = dec(L6, SETTING)
                d1.append(v)
                ch += v != raw
                d2.append(SF.decide(SF.run(S6, T, CONF_SLOTS), *SETTING))
            d1, d2 = np.array(d1), np.array(d2)
            changed[(g, c)] = ch / M
            first[(g, c)] = d1
            final[(g, c)] = np.where(d1 == "cap", np.where(d2 == "cap", "cap", "none"), d1)
    fa = {c: float(np.mean(final[("none", c)] != "none")) for c in "n0"}
    cf = {(g, c): float(np.mean(final[(g, c)] == "cap")) for g in GROUPS[1:] for c in "n0"}
    fa1 = {c: float(np.mean(first[("none", c)] != "none")) for c in "n0"}
    cf1 = {(g, c): float(np.mean(first[(g, c)] == "cap")) for g in GROUPS[1:] for c in "n0"}
    mn = "고장 없음은 끝에서만" if SETTING[2] >= 10 ** 9 else f"고장 없음 최소 {SETTING[2]}틱"
    print(f"\n확인 걷기 칸: {' '.join(CONF_SLOTS)}")
    print(f"\n판정 설정 ACCEPT {SETTING[0]} · MARGIN {SETTING[1]} · {mn}, 식별 {T}초, 확인 걷기, 무작위 6개 묶음 {M}개")
    print("\n|무엇을 재나|교란|교란 없음|한도|확인 없이 (교란 · 교란 없음)|")
    print("|---|---:|---:|---:|---|")
    print(f"|오경보 (고장 없음 묶음을 고장으로 판정)|{100 * fa['n']:.1f}%|{100 * fa['0']:.1f}%|1%|{100 * fa1['n']:.1f}% · {100 * fa1['0']:.1f}%|")
    for g in GROUPS[1:]:
        print(f"|{g[3:5]} K_p 0 묶음을 상한으로 판정|{100 * cf[(g, 'n')]:.1f}%|{100 * cf[(g, '0')]:.1f}%|1%|"
              f"{100 * cf1[(g, 'n')]:.1f}% · {100 * cf1[(g, '0')]:.1f}%|")
    if L.VOTE:
        print(f"\n적기만 함 · 로그별 투표 (6개 중 {L.VOTE}개 이상이 고장일 때만 고장)가 첫 묶음 판정을 바꾼 몫")
        for (g, c), x in sorted(changed.items()):
            print(f"{g} · {c}: {100 * x:.1f}%")
    print("\n적기만 함 · 확인 걷기를 한 몫 (첫 묶음이 상한)")
    for (g, c), d in sorted(first.items()):
        print(f"{g} · {c}: {100 * np.mean(d == 'cap'):.1f}%")
    print("\n적기만 함 · 확인 뒤 판정 분포")
    for (g, c), d in sorted(final.items()):
        u, k = np.unique(d, return_counts=True)
        print(f"{g} · {c}: " + ", ".join(f"{x} {100 * y / M:.0f}%" for x, y in sorted(zip(u, k), key=lambda t: -t[1])))
    ok = max(fa.values()) <= LIMIT and max(cf.values()) <= LIMIT
    print(f"\nA {'met' if ok else 'not met'}")
    routes = {}
    for k, d1 in first.items():
        d2c = final[k] == "cap"
        routes[k] = np.where(d1 == "none", "none", np.where(d2c, "cap", "fallback"))
    print("\n|무리 · 조건|경로 none|경로 cap (재학습)|경로 fallback (고정 낮은 상한 정책)|")
    print("|---|---:|---:|---:|")
    for (g, c), r in sorted(routes.items()):
        print(f"|{g} · {c}|{100 * np.mean(r == 'none'):.1f}%|{100 * np.mean(r == 'cap'):.1f}%|{100 * np.mean(r == 'fallback'):.1f}%|")
    rf = {c: float(np.mean(routes[("none", c)] != "none")) for c in "n0"}
    print(f"\nROUTE_FREE n {rf['n']:.4f} 0 {rf['0']:.4f}")
    print(f"C {'met' if max(rf.values()) <= LIMIT else 'not met'} (고장 없음 묶음이 none 밖으로 가는 몫: 교란 {100 * rf['n']:.1f}%, 없음 {100 * rf['0']:.1f}%, 한도 1%)")


if __name__ == "__main__":
    main()
