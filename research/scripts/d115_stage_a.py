"""Design 115 criterion A (stage B, fresh logs): d108_stage_a.py with the size gate of design 115.
Class setting and identification length from D108_SETTING="ACCEPT MARGIN MIN_NONE IDENT_SECONDS"; the size plan from
D115_PLAN="KNOWN READ" (offset 6 x 10 s at the known cap, read argmin or lbX); gate D115_GATE (default 0.55).
Over M random 6-log sets per group and condition (rng 108, as d108_stage_a.py), each paired with an offset set of 6 logs drawn
(rng 115) from this design's offset logs of the same condition (OFFSETS.txt, one log name per line, scored in CAPS.npz):
  read size c = read(ident) - (read(offset) - KNOWN), rounded to 0.01; a "cap" class with c > GATE becomes "none".
  false alarm = share of fault-free sets whose gated class is not "none" (<= 1 % per condition);
  confusion   = share of leg K_p 0 sets whose gated class is "cap" (<= 1 % per leg and condition).
Reported, not judged: the ungated numbers, the read size of fault-free sets, falls per log. Prints "A met" or "A not met".
Usage (simdist image): d115_stage_a.py FREE.npz CAPS.npz OFFSETS.txt [M]"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d90_lib import Scores  # noqa: E402
from d102_dev import READS, SLOTS, Steps, read  # noqa: E402

a_, m_, n_, t_ = os.environ["D108_SETTING"].split()
SETTING, T = (float(a_), float(m_), int(n_)), int(t_)
k_, r_ = os.environ["D115_PLAN"].split()
KNOWN, TAU = float(k_), READS[r_]
GATE, LIMIT, TO = float(os.environ.get("D115_GATE", "0.55")), 0.01, 10
GROUPS = ("none", "legFL0", "legRR0")


def main():
    F, Z = Scores(sys.argv[1]), Scores(sys.argv[2])
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    assert list(Z.names) == list(F.names) and np.allclose(Z.caps, F.caps)
    names = [x.strip() for x in open(sys.argv[3]) if x.strip()]
    offs = {c: sorted(n for n in names if n.split("_")[1] == c) for c in "n0"}
    for c in "n0":
        assert len(offs[c]) >= 12 and all(n in Z.logs for n in offs[c]), (c, len(offs[c]))
        assert all(n.startswith(f"pcap{round(KNOWN * 100)}_") for n in offs[c])
    print(f"size gate {GATE}, offset known {KNOWN} read {r_}, offset logs n {len(offs['n'])} 0 {len(offs['0'])}")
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

    def Jsum(z, n, TT):
        return sum(z.z[f"{n}/{s}/A/fine"][z.ticks(n, s, TT)].sum(0) for s in SLOTS)

    JF = {n: Jsum(F, n, T) for n in F.logs}
    JO = {n: Jsum(Z, n, TO) for n in set(offs["n"]) | set(offs["0"])}
    rng, rng2 = np.random.default_rng(108), np.random.default_rng(115)
    dec, siz = {}, {}
    for g in GROUPS:
        for c in "n0":
            Lg = logs(g, c)
            d, s = [], []
            for _ in range(M):
                L6 = list(rng.choice(Lg, 6, replace=False))
                O6 = list(rng2.choice(offs[c], 6, replace=False))
                d.append(SF.decide(SF.run(L6, T), *SETTING))
                s.append(round(read(sum(JF[n] for n in L6), F.caps, TAU) - (read(sum(JO[n] for n in O6), Z.caps, TAU) - KNOWN), 2))
            dec[(g, c)], siz[(g, c)] = np.array(d), np.array(s)
    gated = {k: np.where((v == "cap") & (siz[k] > GATE + 1e-9), "none", v) for k, v in dec.items()}
    fa = {c: float(np.mean(gated[("none", c)] != "none")) for c in "n0"}
    cf = {(g, c): float(np.mean(gated[(g, c)] == "cap")) for g in GROUPS[1:] for c in "n0"}
    fa0 = {c: float(np.mean(dec[("none", c)] != "none")) for c in "n0"}
    cf0 = {(g, c): float(np.mean(dec[(g, c)] == "cap")) for g in GROUPS[1:] for c in "n0"}
    mn = "고장 없음은 끝에서만" if SETTING[2] >= 10 ** 9 else f"고장 없음 최소 {SETTING[2]}틱"
    print(f"\n판정 설정 ACCEPT {SETTING[0]} · MARGIN {SETTING[1]} · {mn}, 식별 {T}초, 크기 문턱 {GATE}, 무작위 6개 묶음 {M}개")
    print("\n|무엇을 재나|교란|교란 없음|한도|문턱 없이 (교란 · 교란 없음)|")
    print("|---|---:|---:|---:|---|")
    print(f"|오경보 (고장 없음 묶음을 고장으로 판정)|{100 * fa['n']:.1f}%|{100 * fa['0']:.1f}%|1%|{100 * fa0['n']:.1f}% · {100 * fa0['0']:.1f}%|")
    for g in GROUPS[1:]:
        print(f"|{g[3:5]} K_p 0 묶음을 상한으로 판정|{100 * cf[(g, 'n')]:.1f}%|{100 * cf[(g, '0')]:.1f}%|1%|"
              f"{100 * cf0[(g, 'n')]:.1f}% · {100 * cf0[(g, '0')]:.1f}%|")
    print("\n적기만 함 · 고장 없음 묶음의 읽은 크기 (5%, 50%, 95%)")
    for c in "n0":
        v = siz[("none", c)]
        print(f"none · {c}: {np.quantile(v, 0.05):.2f} {np.quantile(v, 0.5):.2f} {np.quantile(v, 0.95):.2f}, 0.55 넘는 몫 {100 * np.mean(v > GATE + 1e-9):.1f}%")
    print("\n적기만 함 · 문턱 뒤 판정 분포")
    for (g, c), d in sorted(gated.items()):
        u, k = np.unique(d, return_counts=True)
        print(f"{g} · {c}: " + ", ".join(f"{x} {100 * y / M:.0f}%" for x, y in sorted(zip(u, k), key=lambda t: -t[1])))
    ok = max(fa.values()) <= LIMIT and max(cf.values()) <= LIMIT
    print(f"\nA {'met' if ok else 'not met'}")


if __name__ == "__main__":
    main()
