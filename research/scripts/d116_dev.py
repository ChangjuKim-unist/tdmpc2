"""Design 116 stage A (development, registered selection rule): design-102 selection with a confirmation walk.
Rule C: the first 6-log set is decided by the design-72 rule (setting ACCEPT x MARGIN x MIN_NONE). If it says "cap", a second,
disjoint 6-log set (same walker, speeds, identification length) is decided from zero evidence with the same setting; the session is
"cap" only if the second set also says "cap", otherwise "none". Other first-set classes are kept. Size and range come from the
first set and its offset set (the design-101 plan, unchanged).
Everything else is d102_dev.py: the same 72 settings and order, the same 16 plans, the same first-set and offset draws (rng 101 for
cap sessions, rng 102 for fault-free and leg K_p 0 sets), the same limits. Second sets: rng 116, from the same pool without the
first set (cap sessions: the offset set may share logs with the second set when the true cap equals the known cap).
  false alarm  = share of fault-free sets whose confirmed class is not "none"   (<= 1 % in n and 0)
  confusion    = share of leg K_p 0 sets whose confirmed class is "cap"          (<= 1 % per leg and condition)
  cap decision = share of cap-session draws whose confirmed class is "cap"       (>= 99 % at every cap and condition)
  plus misses <= 1 % and |mean size error| <= 0.05 (first set, design 101). Plan choice: the design-101 rule (fewest nuisance
  walking falls of the first set and the offset set, then less walking time, then smaller mean |error|).
Prints "SELECTED_CLASS ACCEPT MARGIN MIN_NONE" and "SELECTED <plan>", or "SELECTED NONE". Reported only: the first-set-only
numbers (as d102_dev.py) and the share of draws that walk the second set.
Test only: D102_GROUPS as in d102_dev.py.
Usage (simdist image): d116_dev.py DEV_CAPS.npz FREE.npz [M]"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d90_lib import Scores  # noqa: E402
from d102_dev import CAPS, DOWN, ERRMAX, FLOOR, LIMIT, OFFSETS, READS, SETTINGS, SLOTS, TOL, WIDTH, Steps, read  # noqa: E402


def confirm(d1, d2):
    return np.where(d1 == "cap", np.where(d2 == "cap", "cap", "none"), d1)


def main():
    Z, F = Scores(sys.argv[1]), Scores(sys.argv[2])
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    assert list(Z.names) == list(F.names)
    caps = Z.caps
    groups = dict(none="none", legFL0="legFL0", legRR0="legRR0")
    for kv in filter(None, os.environ.get("D102_GROUPS", "").split(",")):
        k, v = kv.split("=")
        groups[k] = v
    SZ, SF = Steps(Z), Steps(F)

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
    rng = np.random.default_rng(102)
    G = ("none", "legFL0", "legRR0")
    fdraws = {(g, cond): [list(rng.choice(logs(F, groups[g], cond), 6, replace=False)) for _ in range(M)] for g in G for cond in "n0"}
    rng = np.random.default_rng(116)
    second = {}
    for (true, cond, oname), d in draws.items():
        ident = logs(Z, f"pcap{round(true * 100)}", cond)
        second[(true, cond, oname)] = [list(rng.choice([n for n in ident if n not in ti], 6, replace=False)) for ti, _ in d]
    fsecond = {}
    for (g, cond), d in fdraws.items():
        pool = logs(F, groups[g], cond)
        fsecond[(g, cond)] = [list(rng.choice([n for n in pool if n not in s], 6, replace=False)) for s in d]

    print()
    print("|무리 · 조건|로그 수|로그당 걷기 낙상|로그당 정지 구간 낙상|로그당 걷는 시간 (초)|")
    print("|---|---:|---:|---:|---:|")
    for (g, cond) in sorted(fdraws):
        Lg = logs(F, groups[g], cond)
        fl = [F.falls([n], 10) for n in Lg]
        print(f"|{g} · {cond}|{len(Lg)}|{np.mean([x[0] for x in fl]):.1f}|{np.mean([x[1] for x in fl]):.1f}|{np.mean([x[2] for x in fl]):.0f}|")

    size = {}
    for TI in (5, 10):
        def J(n, T):
            return sum(Z.z[f"{n}/{s}/A/fine"][Z.ticks(n, s, T)].sum(0) for s in SLOTS)
        JI = {n: J(n, TI) for n in Z.logs}
        JO = {n: J(n, 10) for n in Z.logs}
        FI = {n: Z.falls([n], TI) for n in Z.logs}
        FO = {n: Z.falls([n], 10) for n in Z.logs}
        for oname, known in OFFSETS.items():
            for rname, tau in READS.items():
                plan = f"model F · ident 6x{TI}s · offset {oname} 6x10s · read {rname}"
                cells = {}
                for cond in "n0":
                    for true in CAPS:
                        miss, fw, ws, errs = 0, [], [], []
                        for ti, to in draws[(true, cond, oname)]:
                            c = round(read(sum(JI[n] for n in ti), caps, tau) - (read(sum(JO[n] for n in to), caps, tau) - known), 2)
                            lo = round(max(c - DOWN, FLOOR), 2)
                            miss += (true < lo - TOL - 1e-9) or (true > lo + WIDTH + TOL + 1e-9)
                            fw.append(sum(FI[n][0] for n in ti) + sum(FO[n][0] for n in to))
                            ws.append(sum(FI[n][2] for n in ti) + sum(FO[n][2] for n in to))
                            errs.append(c - true)
                        cells[(true, cond)] = (miss / M, float(np.mean(errs)), float(np.std(errs)), float(np.mean(fw)), float(np.mean(ws)))
                size[plan] = (TI, oname, cells)

    cst = {(TI, key, i): SZ.run(ti, TI) for TI in (5, 10) for key, d in draws.items() for i, (ti, _) in enumerate(d)}
    cst2 = {(TI, key, i): SZ.run(s, TI) for TI in (5, 10) for key, d in second.items() for i, s in enumerate(d)}
    fst = {(TI, key, i): SF.run(s, TI) for TI in (5, 10) for key, d in fdraws.items() for i, s in enumerate(d)}
    fst2 = {(TI, key, i): SF.run(s, TI) for TI in (5, 10) for key, d in fsecond.items() for i, s in enumerate(d)}

    print()
    print("|판정 설정 (ACCEPT · MARGIN · MIN_NONE)|식별 길이|오경보 n · 0|FL K_p 0 → 상한 n · 0|RR K_p 0 → 상한 n · 0|"
          "상한 세션의 상한 판정 최소 (P48 · P36)|(확인 없이) 오경보 n · 0|(확인 없이) 상한 최소 P48 · P36|"
          "확인 걷기를 한 몫: 고장 없음 n · 0, 상한 세션 평균|")
    print("|---|---|---|---|---|---|---|---|---|")
    chosen = None
    for a, m, mn in SETTINGS:
        ok_free, cap_rate = {}, {}
        for TI in (5, 10):
            def dec(st, key):
                return np.array([SF.decide(st[(TI, key, i)], a, m, mn) for i in range(M)])
            fin, first = {}, {}
            for key in fdraws:
                d1, d2 = dec(fst, key), dec(fst2, key)
                first[key], fin[key] = d1, confirm(d1, d2)
            fa = {c: float(np.mean(fin[("none", c)] != "none")) for c in "n0"}
            fa1 = {c: float(np.mean(first[("none", c)] != "none")) for c in "n0"}
            cf = {(g, c): float(np.mean(fin[(g, c)] == "cap")) for g in G[1:] for c in "n0"}
            walked = {c: float(np.mean(first[("none", c)] == "cap")) for c in "n0"}
            ok_free[TI] = max(fa.values()) <= LIMIT and max(cf.values()) <= LIMIT
            c1, cw = {}, []
            for key in draws:
                d1 = np.array([SZ.decide(cst[(TI, key, i)], a, m, mn) for i in range(M)])
                d2 = np.array([SZ.decide(cst2[(TI, key, i)], a, m, mn) for i in range(M)])
                true, cond, oname = key
                cap_rate[(TI, oname, true, cond)] = float(np.mean(confirm(d1, d2) == "cap"))
                c1[(oname, true, cond)] = float(np.mean(d1 == "cap"))
                cw.append(float(np.mean(d1 == "cap")))
            mins = [min(cap_rate[(TI, o, t, c)] for t in CAPS for c in "n0") for o in OFFSETS]
            mins1 = [min(c1[(o, t, c)] for t in CAPS for c in "n0") for o in OFFSETS]
            print(f"|{a} · {m} · {'끝' if mn >= 10 ** 9 else mn}|{TI}초|{100 * fa['n']:.1f}% · {100 * fa['0']:.1f}%|"
                  f"{100 * cf[('legFL0', 'n')]:.1f}% · {100 * cf[('legFL0', '0')]:.1f}%|{100 * cf[('legRR0', 'n')]:.1f}% · {100 * cf[('legRR0', '0')]:.1f}%|"
                  f"{100 * mins[0]:.1f}% · {100 * mins[1]:.1f}%|{100 * fa1['n']:.1f}% · {100 * fa1['0']:.1f}%|{100 * mins1[0]:.1f}% · {100 * mins1[1]:.1f}%|"
                  f"{100 * walked['n']:.1f}% · {100 * walked['0']:.1f}%, {100 * np.mean(cw):.0f}%|")
        if chosen is None:
            good = []
            for plan, (TI, oname, cells) in size.items():
                if not ok_free[TI]:
                    continue
                q = all(cells[(t, c)][0] <= LIMIT and abs(cells[(t, c)][1]) <= ERRMAX + 1e-9 and cap_rate[(TI, oname, t, c)] >= 0.99
                        for t in CAPS for c in "n0")
                if q:
                    fn = float(np.mean([cells[(t, "n")][3] for t in CAPS]))
                    w = float(np.mean([cells[(t, c)][4] for t in CAPS for c in "n0"]))
                    e = float(np.mean([abs(cells[(t, c)][1]) for t in CAPS for c in "n0"]))
                    good.append((fn, w, e, plan))
            if good:
                chosen = ((a, m, mn), sorted(good)[0][3])

    print()
    print("|계획|상한 · 조건|크기 오차 평균 (표준편차)|0.035 넘게 벗어남|세션당 걷기 낙상 (첫 묶음 + 오프셋)|걷는 시간 (초)|")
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
