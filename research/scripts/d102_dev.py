"""Design 102 stage A (development, registered selection rule): walker-matched thresholds for the design-72 class rule.
Inputs: the design-101 development scores (128 cap logs pcap{CC}_{cond}_23???, 0.9/1.2 m/s, model F) and the new design-102 scores
of fault-free logs none_{cond}_24??? and leg K_p 0 logs legFL0_{cond}_24???, legRR0_{cond}_24??? (same walker, speeds, model).
Class settings: ACCEPT x MARGIN x MIN_NONE (MIN_FAULT 150 and 50-tick blocks unchanged; MIN_NONE 10**9 = "none" only at the end).
Order of preference: ACCEPT ascending (0.98 = design 72 first), then MARGIN descending (1.05 first), then MIN_NONE ascending.
Per identification length TI (5, 10 s per slot, 6 logs), M random 6-log sets per group and condition:
  false alarm  = share of fault-free sets whose class is not "none"            (<= 1 % in n and 0)
  confusion    = share of leg K_p 0 sets whose class is "cap"                   (<= 1 % per leg and condition)
Plans = the 16 plans of design 101 (same draws, rng 101), qualification as design 101 with the class decided under the setting:
misses <= 1 %, class "cap" >= 99 %, |mean size error| <= 0.05 at every cap (0.33, 0.36, 0.43) and condition.
Selection: the first setting (in the order above) for which some plan qualifies and its TI meets the false-alarm and confusion
limits; among those plans the design-101 rule (fewest nuisance walking falls, then less walking time, then smaller mean |error|).
Prints "SELECTED_CLASS ACCEPT MARGIN MIN_NONE" and "SELECTED <plan>", or "SELECTED NONE".
Test only: D102_GROUPS="none=pcap48,legFL0=pcap43,legRR0=pcap36" maps the groups to other log prefixes.
Usage (simdist image): d102_dev.py DEV101.npz FREE.npz [M]"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d90_lib import Scores, cls  # noqa: E402

DOWN, WIDTH, FLOOR, TOL, ERRMAX, LIMIT = 0.02, 0.10, 0.28, 0.035, 0.05, 0.01
CAPS = (0.33, 0.36, 0.43)
OFFSETS = {"P48": 0.48, "P36": 0.36}
READS = {"argmin": None, "lb0.0005": 0.0005, "lb0.001": 0.001, "lb0.002": 0.002}
ACCEPTS = (0.98, 0.99, 0.995, 0.997, 0.998, 0.999)
MARGINS = (1.05, 1.02, 1.01)
MIN_NONES = (250, 1000, 3000, 10 ** 9)
SETTINGS = [(a, m, n) for a in ACCEPTS for m in MARGINS for n in MIN_NONES]
SLOTS = ("s03", "s06")


def read(J, caps, tau):
    if tau is None:
        return float(caps[int(np.argmin(J))])
    return float(caps[int(np.nonzero(J <= J.min() * (1 + tau))[0][0])])


class Steps:
    """Per-block running quantities of the design-72 sequential rule (d90_lib.Scores.decide), computed once per log set."""

    def __init__(self, z):
        self.z, self.cache = z, {}
        self.fam = [cls(h) for h in z.names]
        self.none = z.names.index("none")
        u = sorted(set(self.fam))
        self.fid = np.array([u.index(f) for f in self.fam])

    def blocks(self, n, s, T):
        k = (n, s, T)
        if k not in self.cache:
            X = self.z.z[f"{n}/{s}/A/coarse"][self.z.ticks(n, s, T)]
            idx = list(range(0, len(X), L.BLOCK))
            self.cache[k] = (np.array([X[i:i + L.BLOCK].sum(0, dtype=np.float64) for i in idx]).reshape(-1, X.shape[1]),
                             np.array([len(X[i:i + L.BLOCK]) for i in idx]))
        return self.cache[k]

    def run(self, names, T, slots=SLOTS):
        parts = [self.blocks(n, s, T) for n in names for s in slots]
        cum = np.cumsum(np.concatenate([p[0] for p in parts]), 0)
        cnt = np.cumsum(np.concatenate([p[1] for p in parts]))
        b = cum.argmin(1)
        best = cum[np.arange(len(b)), b]
        r = best / cum[:, self.none]
        other = np.where(self.fid[None, :] != self.fid[b][:, None], cum, np.inf).min(1)
        return b, r, other / best, cnt

    def decide(self, st, accept, margin, min_none):
        b, r, mg, n = st
        fault = (b != self.none) & (r < accept) & (n >= L.MIN_FAULT) & (mg >= margin)
        stop_none = (n >= min_none) & (r >= accept)
        kf = int(np.argmax(fault)) if fault.any() else len(b)
        kn = int(np.argmax(stop_none)) if stop_none.any() else len(b)
        if kf < kn:
            return self.fam[b[kf]]
        if kn < kf:
            return "none"
        return self.fam[b[-1]] if b[-1] != self.none and r[-1] < accept else "none"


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

    # check the fast rule against d90_lib.Scores.decide with the design-72 thresholds
    rng = np.random.default_rng(7)
    agree = 0
    for _ in range(200):
        L6 = list(rng.choice(Z.logs, 6, replace=False))
        T = (5, 10)[int(rng.integers(2))]
        agree += SZ.decide(SZ.run(L6, T), L.ACCEPT, L.MARGIN, L.MIN_NONE) == Z.decide(L6, T, "A")[0]
    print(f"check: fast rule equals d90_lib decide in {agree} of 200 random sets")
    assert agree == 200

    # cap-session draws exactly as d101_dev.py (rng 101, same order)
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

    # fault-free and leg K_p 0 draws (rng 102)
    rng = np.random.default_rng(102)
    fdraws = {(g, cond): [list(rng.choice(logs(F, groups[g], cond), 6, replace=False)) for _ in range(M)]
              for g in ("none", "legFL0", "legRR0") for cond in "n0"}

    print()
    print("|무리 · 조건|로그 수|로그당 걷기 낙상|로그당 정지 구간 낙상|로그당 걷는 시간 (초)|")
    print("|---|---:|---:|---:|---:|")
    for (g, cond) in sorted({(g, c) for g, c in fdraws}):
        Lg = logs(F, groups[g], cond)
        fl = [F.falls([n], 10) for n in Lg]
        print(f"|{g} · {cond}|{len(Lg)}|{np.mean([x[0] for x in fl]):.1f}|{np.mean([x[1] for x in fl]):.1f}|{np.mean([x[2] for x in fl]):.0f}|")

    # size statistics per plan (independent of the class setting)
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

    # class steps, computed once per set
    cst = {(TI, key, i): SZ.run(ti, TI) for TI in (5, 10) for key, d in draws.items() for i, (ti, _) in enumerate(d)}
    fst = {(TI, key, i): SF.run(s, TI) for TI in (5, 10) for key, d in fdraws.items() for i, s in enumerate(d)}

    print()
    print("|판정 설정 (ACCEPT · MARGIN · MIN_NONE)|식별 길이|오경보 n · 0|FL K_p 0 → 상한 n · 0|RR K_p 0 → 상한 n · 0|"
          "다리 고장 맞힘 FL · RR (n, 0 평균)|상한 세션의 상한 판정 최소 (P48 · P36)|")
    print("|---|---|---|---|---|---|---|")
    chosen = None
    for a, m, mn in SETTINGS:
        ok_free, cap_rate = {}, {}
        for TI in (5, 10):
            def rate(g, cond, want, neg=False):
                v = [SF.decide(fst[(TI, (g, cond), i)], a, m, mn) for i in range(M)]
                return float(np.mean([(x != want) if neg else (x == want) for x in v]))
            fa = {c: rate("none", c, "none", neg=True) for c in "n0"}
            cf = {(g, c): rate(g, c, "cap") for g in ("legFL0", "legRR0") for c in "n0"}
            right = {g: np.mean([rate(g, c, g[3:5]) for c in "n0"]) for g in ("legFL0", "legRR0")}
            ok_free[TI] = max(fa.values()) <= LIMIT and max(cf.values()) <= LIMIT
            for oname in OFFSETS:
                for cond in "n0":
                    for true in CAPS:
                        key = (true, cond, oname)
                        cap_rate[(TI, oname, true, cond)] = float(np.mean(
                            [SZ.decide(cst[(TI, key, i)], a, m, mn) == "cap" for i in range(M)]))
            mins = [min(cap_rate[(TI, o, t, c)] for t in CAPS for c in "n0") for o in OFFSETS]
            print(f"|{a} · {m} · {'끝' if mn >= 10 ** 9 else mn}|{TI}초|{100 * fa['n']:.1f}% · {100 * fa['0']:.1f}%|"
                  f"{100 * cf[('legFL0', 'n')]:.1f}% · {100 * cf[('legFL0', '0')]:.1f}%|{100 * cf[('legRR0', 'n')]:.1f}% · {100 * cf[('legRR0', '0')]:.1f}%|"
                  f"{100 * right['legFL0']:.0f}% · {100 * right['legRR0']:.0f}%|{100 * mins[0]:.1f}% · {100 * mins[1]:.1f}%|")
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
