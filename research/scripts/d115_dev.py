"""Design 115 stage A (development, registered selection rule): design-102 selection with a size gate on the cap decision.
A "cap" class is final only if the read size c (the plan's offset-corrected read, rounded to 0.01) is <= GATE (D115_GATE, default
0.55); otherwise the session is "none". Everything else is d102_dev.py: the same 72 class settings in the same order, the same
16 plans and draws (rng 101 for cap sessions, rng 102 for fault-free and leg K_p 0 sets), the same limits.
Because the gate needs a size read, fault-free and leg sets get offset sets too: 6 logs drawn (rng 115, per group, condition and
offset plan) from the development cap logs at the known cap of the plan (pcap48 or pcap36, same condition), read over 10 s.
Per setting and plan (identification length TI, offset, read), with the gate:
  false alarm  = share of fault-free sets whose gated class is not "none"     (<= 1 % in n and 0)
  confusion    = share of leg K_p 0 sets whose gated class is "cap"            (<= 1 % per leg and condition)
  cap decision = share of cap-session draws whose gated class is "cap"         (>= 99 % at every cap and condition)
  plus misses <= 1 % and |mean size error| <= 0.05 (design 101, unchanged by the gate).
Selection: the first setting (d102 order) with a qualifying plan; among its qualifying plans the design-101 rule (fewest nuisance
walking falls, then less walking time, then smaller mean |error|). Prints "SELECTED_CLASS ACCEPT MARGIN MIN_NONE" and
"SELECTED <plan>", or "SELECTED NONE". Reported only: the ungated table of d102_dev.py and the read size of fault-free sets.
Test only: D102_GROUPS as in d102_dev.py.
Usage (simdist image): d115_dev.py DEV_CAPS.npz FREE.npz [M]"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d90_lib import Scores  # noqa: E402
from d102_dev import CAPS, DOWN, ERRMAX, FLOOR, LIMIT, OFFSETS, READS, SETTINGS, SLOTS, TOL, WIDTH, Steps, read  # noqa: E402

GATE = float(os.environ.get("D115_GATE", "0.55"))


def main():
    Z, F = Scores(sys.argv[1]), Scores(sys.argv[2])
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    assert list(Z.names) == list(F.names) and np.allclose(Z.caps, F.caps)
    caps = Z.caps
    groups = dict(none="none", legFL0="legFL0", legRR0="legRR0")
    for kv in filter(None, os.environ.get("D102_GROUPS", "").split(",")):
        k, v = kv.split("=")
        groups[k] = v
    SZ, SF = Steps(Z), Steps(F)
    print(f"size gate: cap final only if read size <= {GATE}")

    rng = np.random.default_rng(7)
    agree = 0
    for _ in range(200):
        L6 = list(rng.choice(Z.logs, 6, replace=False))
        T = (5, 10)[int(rng.integers(2))]
        agree += SZ.decide(SZ.run(L6, T), L.ACCEPT, L.MARGIN, L.MIN_NONE) == Z.decide(L6, T, "A")[0]
    print(f"check: fast rule equals d90_lib decide in {agree} of 200 random sets")
    assert agree == 200

    def logs(z, prefix, cond):
        Lg = sorted(n for n in z.logs if n.startswith(f"{prefix}_{cond}_"))
        assert len(Lg) >= 12, (prefix, cond, len(Lg))
        return Lg

    # cap-session draws exactly as d101_dev.py / d102_dev.py (rng 101, same order)
    rng = np.random.default_rng(101)
    draws = {}
    for cond in "n0":
        for true in CAPS:
            ident = logs(Z, f"pcap{round(true * 100)}", cond)
            for oname, known in OFFSETS.items():
                offp = logs(Z, f"pcap{round(known * 100)}", cond)
                d = []
                for _ in range(M):
                    ti = list(rng.choice(ident, 6, replace=False))
                    to = list(rng.choice([n for n in offp if n not in ti], 6, replace=False))
                    d.append((ti, to))
                draws[(true, cond, oname)] = d
    # fault-free and leg K_p 0 draws exactly as d102_dev.py (rng 102)
    rng = np.random.default_rng(102)
    G = ("none", "legFL0", "legRR0")
    fdraws = {(g, cond): [list(rng.choice(logs(F, groups[g], cond), 6, replace=False)) for _ in range(M)] for g in G for cond in "n0"}
    # offset sets for the fault-free and leg sets (rng 115)
    rng = np.random.default_rng(115)
    foff = {(g, cond, oname): [list(rng.choice(logs(Z, f"pcap{round(known * 100)}", cond), 6, replace=False)) for _ in range(M)]
            for g in G for cond in "n0" for oname, known in OFFSETS.items()}

    def Jsum(z, n, T):
        return sum(z.z[f"{n}/{s}/A/fine"][z.ticks(n, s, T)].sum(0) for s in SLOTS)

    JO = {n: Jsum(Z, n, 10) for n in Z.logs}
    FO = {n: Z.falls([n], 10) for n in Z.logs}
    size, csz, fsz = {}, {}, {}
    for TI in (5, 10):
        JI = {n: Jsum(Z, n, TI) for n in Z.logs}
        JF = {n: Jsum(F, n, TI) for n in F.logs}
        FI = {n: Z.falls([n], TI) for n in Z.logs}
        for oname, known in OFFSETS.items():
            for rname, tau in READS.items():
                plan = f"model F · ident 6x{TI}s · offset {oname} 6x10s · read {rname}"
                cells = {}
                for cond in "n0":
                    for true in CAPS:
                        miss, fw, ws, errs, cs = 0, [], [], [], []
                        for ti, to in draws[(true, cond, oname)]:
                            c = round(read(sum(JI[n] for n in ti), caps, tau) - (read(sum(JO[n] for n in to), caps, tau) - known), 2)
                            lo = round(max(c - DOWN, FLOOR), 2)
                            miss += (true < lo - TOL - 1e-9) or (true > lo + WIDTH + TOL + 1e-9)
                            fw.append(sum(FI[n][0] for n in ti) + sum(FO[n][0] for n in to))
                            ws.append(sum(FI[n][2] for n in ti) + sum(FO[n][2] for n in to))
                            errs.append(c - true)
                            cs.append(c)
                        cells[(true, cond)] = (miss / M, float(np.mean(errs)), float(np.std(errs)), float(np.mean(fw)), float(np.mean(ws)))
                        csz[(plan, true, cond)] = np.array(cs)
                for g in G:
                    for cond in "n0":
                        fsz[(plan, g, cond)] = np.array([
                            round(read(sum(JF[n] for n in s), caps, tau) - (read(sum(JO[n] for n in o), caps, tau) - known), 2)
                            for s, o in zip(fdraws[(g, cond)], foff[(g, cond, oname)])])
                size[plan] = (TI, oname, cells)

    cst = {(TI, key, i): SZ.run(ti, TI) for TI in (5, 10) for key, d in draws.items() for i, (ti, _) in enumerate(d)}
    fst = {(TI, key, i): SF.run(s, TI) for TI in (5, 10) for key, d in fdraws.items() for i, s in enumerate(d)}

    print("\n고장 없음 묶음의 읽은 크기 (등록 안 함과 같은 성격의 보고, 판정과 무관하게 모든 묶음)")
    print("|계획|조건|5%|50%|95%|0.55 넘는 몫|")
    print("|---|---|---:|---:|---:|---:|")
    for plan in size:
        for cond in "n0":
            v = fsz[(plan, "none", cond)]
            print(f"|{plan}|{cond}|{np.quantile(v, 0.05):.2f}|{np.quantile(v, 0.5):.2f}|{np.quantile(v, 0.95):.2f}|{100 * np.mean(v > GATE + 1e-9):.1f}%|")

    print("\n크기 문턱을 넣은 판정 (계획마다)")
    print("|판정 설정 (ACCEPT · MARGIN · MIN_NONE)|계획|오경보 n · 0|다리 K_p 0 → 상한 최대|상한 세션의 상한 판정 최소|(문턱 없이) 오경보 n · 0|자격|")
    print("|---|---|---|---:|---:|---|---|")
    chosen = None
    for a, m, mn in SETTINGS:
        dc = {(TI, key): np.array([SZ.decide(cst[(TI, key, i)], a, m, mn) for i in range(M)]) for TI in (5, 10) for key in draws}
        df = {(TI, key): np.array([SF.decide(fst[(TI, key, i)], a, m, mn) for i in range(M)]) for TI in (5, 10) for key in fdraws}
        good = []
        for plan, (TI, oname, cells) in size.items():
            def gated(dec, c):
                return np.where((dec == "cap") & (c > GATE + 1e-9), "none", dec)
            fa = {c: float(np.mean(gated(df[(TI, ("none", c))], fsz[(plan, "none", c)]) != "none")) for c in "n0"}
            fa0 = {c: float(np.mean(df[(TI, ("none", c))] != "none")) for c in "n0"}
            cf = max(float(np.mean(gated(df[(TI, (g, c))], fsz[(plan, g, c)]) == "cap")) for g in G[1:] for c in "n0")
            cr = {(t, c): float(np.mean(gated(dc[(TI, (t, c, oname))], csz[(plan, t, c)]) == "cap")) for t in CAPS for c in "n0"}
            q = (max(fa.values()) <= LIMIT and cf <= LIMIT and
                 all(cells[(t, c)][0] <= LIMIT and abs(cells[(t, c)][1]) <= ERRMAX + 1e-9 and cr[(t, c)] >= 0.99 for t in CAPS for c in "n0"))
            print(f"|{a} · {m} · {'끝' if mn >= 10 ** 9 else mn}|{plan}|{100 * fa['n']:.1f}% · {100 * fa['0']:.1f}%|{100 * cf:.1f}%|"
                  f"{100 * min(cr.values()):.1f}%|{100 * fa0['n']:.1f}% · {100 * fa0['0']:.1f}%|{'예' if q else '아니오'}|")
            if q:
                fn = float(np.mean([cells[(t, "n")][3] for t in CAPS]))
                w = float(np.mean([cells[(t, c)][4] for t in CAPS for c in "n0"]))
                e = float(np.mean([abs(cells[(t, c)][1]) for t in CAPS for c in "n0"]))
                good.append((fn, w, e, plan))
        if good and chosen is None:
            chosen = ((a, m, mn), sorted(good)[0][3])

    print()
    print("|계획|상한 · 조건|크기 오차 평균 (표준편차)|0.035 넘게 벗어남|세션당 걷기 낙상|걷는 시간 (초)|")
    print("|---|---|---:|---:|---:|---:|")
    for plan, (TI, oname, cells) in size.items():
        for cond in "n0":
            for t in CAPS:
                mr, me, sd, fw, ws = cells[(t, cond)]
                print(f"|{plan}|{t:.2f} · {cond}|{me:+.3f} ({sd:.3f})|{100 * mr:.1f}%|{fw:.1f}|{ws:.0f}|")
    print()
    if chosen:
        (a, m, mn), plan = chosen
        print(f"SELECTED_CLASS {a} {m} {mn}")
        print(f"SELECTED {plan}")
    else:
        print("SELECTED NONE")


if __name__ == "__main__":
    main()
