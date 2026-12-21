"""Design 101 stage A (development, registered selection rule): student-walked identification at fast commands (walk slots 0.9 and
1.2 m/s) with the residual model calibrated on student-walked calibration walks at the same speeds (model F). Logs: 128
development logs pcap{CC}_{cond}_{seed} (CC in 33, 36, 43, 48; 16 per cap and condition, 10 walking s per slot), scored by
d90_extract.py with that calibration -> F.npz. Plans = identification length TI (5, 10 s per slot, 6 logs) x offset (P48, P36; 6 logs
of 10 s) x size reading (argmin, lb0.0005, lb0.001, lb0.002), 16 plans; evaluation, qualification and selection exactly as
d100_dev.py (misses <= 1 %, class "cap" >= 99 %, |mean error| <= 0.05 at every cap and condition; fewest nuisance walking falls,
then less walking time, then smaller mean |error|). Usage (simdist image): d101_dev.py F.npz [M]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores  # noqa: E402

DOWN, WIDTH, FLOOR, TOL, ERRMAX = 0.02, 0.10, 0.28, 0.035, 0.05
CAPS = (0.33, 0.36, 0.43)
OFFSETS = {"P48": 0.48, "P36": 0.36}
READS = {"argmin": None, "lb0.0005": 0.0005, "lb0.001": 0.001, "lb0.002": 0.002}


def read(J, caps, tau):
    if tau is None:
        return float(caps[int(np.argmin(J))])
    return float(caps[int(np.nonzero(J <= J.min() * (1 + tau))[0][0])])


def main():
    Z = {"F": Scores(sys.argv[1])}
    M = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    caps = Z["F"].caps
    rng = np.random.default_rng(101)

    def logs(cap, cond):
        L = sorted(n for n in Z["F"].logs if n.startswith(f"pcap{round(cap * 100)}_{cond}_"))
        assert len(L) >= 12
        return L

    def J(z, n, T):
        return sum(z.z[f"{n}/{s}/A/fine"][z.ticks(n, s, T)].sum(0) for s in ("s03", "s06"))

    # same draws for every plan: per (cap, cond, offset) M pairs (identification 6, offset 6, disjoint)
    draws = {}
    for cond in "n0":
        for true in CAPS:
            ident = logs(true, cond)
            for oname, known in OFFSETS.items():
                offp = logs(known, cond)
                d = []
                for _ in range(M):
                    ti = list(rng.choice(ident, 6, replace=False))
                    to = list(rng.choice([n for n in offp if n not in ti], 6, replace=False))
                    d.append((ti, to))
                draws[(true, cond, oname)] = d
    rows, summary = [], {}
    cls_cache = {}
    for model, z in Z.items():
        for TI in (5, 10):
            JI = {n: J(z, n, TI) for n in z.logs}
            JO = {n: J(z, n, 10) for n in z.logs}
            FI = {n: z.falls([n], TI) for n in z.logs}
            FO = {n: z.falls([n], 10) for n in z.logs}
            for oname, known in OFFSETS.items():
                for rname, tau in READS.items():
                    plan = f"model {model} · ident 6x{TI}s · offset {oname} 6x10s · read {rname}"
                    ok, falls_n, walk, abserr = True, [], [], []
                    for cond in "n0":
                        for true in CAPS:
                            miss = cls_ok = 0
                            fw, ws, errs = [], [], []
                            for i, (ti, to) in enumerate(draws[(true, cond, oname)]):
                                raw = read(sum(JI[n] for n in ti), caps, tau)
                                off = read(sum(JO[n] for n in to), caps, tau)
                                c = round(raw - (off - known), 2)
                                lo = round(max(c - DOWN, FLOOR), 2)
                                miss += (true < lo - TOL - 1e-9) or (true > lo + WIDTH + TOL + 1e-9)
                                key = (model, TI, true, cond, oname, i)
                                if key not in cls_cache:
                                    cls_cache[key] = z.decide(ti, TI, "A")[0] == "cap"
                                cls_ok += cls_cache[key]
                                fw.append(sum(FI[n][0] for n in ti) + sum(FO[n][0] for n in to))
                                ws.append(sum(FI[n][2] for n in ti) + sum(FO[n][2] for n in to))
                                errs.append(c - true)
                            mr, cr, me = miss / M, cls_ok / M, float(np.mean(errs))
                            ok &= mr <= 0.01 and cr >= 0.99 and abs(me) <= ERRMAX + 1e-9
                            if cond == "n":
                                falls_n.append(np.mean(fw))
                            walk.append(np.mean(ws))
                            abserr.append(abs(me))
                            rows.append(f"|{plan}|{true:.2f} · {cond}|{me:+.3f} ({np.std(errs):.3f})|{100 * mr:.1f}%|{100 * cr:.1f}%|"
                                        f"{np.mean(fw):.1f}|{np.mean(ws):.0f}|")
                    summary[plan] = (ok, float(np.mean(falls_n)), float(np.mean(walk)), float(np.mean(abserr)))
    print("|계획|상한 · 조건|크기 오차 평균 (표준편차)|0.035 넘게 벗어남|종류 상한|세션당 걷기 낙상|걷는 시간 (초)|")
    print("|---|---|---:|---:|---:|---:|---:|")
    print("\n".join(rows))
    print()
    print("|계획|자격|교란 세션당 걷기 낙상|걷는 시간 (초)|크기 오차 평균의 절댓값 평균|")
    print("|---|---|---:|---:|---:|")
    for plan, (ok, f, w, e) in summary.items():
        print(f"|{plan}|{'있음' if ok else '없음'}|{f:.1f}|{w:.0f}|{e:.3f}|")
    good = sorted((round(f, 6), round(w, 6), e, p) for p, (ok, f, w, e) in summary.items() if ok)
    print()
    print(f"SELECTED {good[0][3]}" if good else "SELECTED NONE")


if __name__ == "__main__":
    main()
