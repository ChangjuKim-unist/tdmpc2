"""Design 99 stage A (development, registered selection rule): which log plan for student-walked identification.
Inputs: DEV.npz = d90_extract.py of the student-walked logs pcap{CC}_{cond}_{seed} (CC in 33, 36, 43, 48; 16 logs per cap and
condition, 10 walking s per speed); D97.npz = design-97 scores (its planner-walked offset logs cap48_{cond}_*, 10 s per speed).
Plans: 6 identification logs (student) of TI in (5, 10) s per speed, and 6 offset logs of 10 s, walked by
  P48: the student at known cap 0.48,   P36: the student at known cap 0.36,   M48: the planner at 0.48 (design-97 logs).
For true caps 0.33, 0.36, 0.43, conditions n and 0, and M resampled sessions: identification logs drawn without replacement from
the 16 of that cap; offset logs from the offset pool (disjoint from the identification draw when the caps coincide).
c = raw - (offset - known) from replicate A (as d97_identify.py), range start lo = max(c - 0.02, 0.28), width 0.10;
miss = true cap more than 0.035 outside [lo, lo + 0.10]; class from the design-72 sequential rule on the identification logs.
Selection (registered in the design-99 document): a plan qualifies when, at each of the three caps and in both conditions, misses
<= 1 % and the class is "cap" in >= 99 % of the sessions. Among qualifying plans: fewest walking falls per nuisance session
(identification + offset logs, mean over caps); ties: less walking time. Prints the table and one last line SELECTED <plan> or
SELECTED NONE. Usage (simdist image): d99_dev.py DEV.npz D97.npz [M]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores  # noqa: E402

DOWN, WIDTH, FLOOR, TOL = 0.02, 0.10, 0.28, 0.035
CAPS = (0.33, 0.36, 0.43)
OFFSETS = {"P48": ("dev", 0.48), "P36": ("dev", 0.36), "M48": ("d97", 0.48)}


def main():
    dev, d97 = Scores(sys.argv[1]), Scores(sys.argv[2])
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    rng = np.random.default_rng(99)
    caps = dev.caps
    assert np.allclose(caps, d97.caps)

    def logs(Z, prefix, cap, cond):
        return sorted(n for n in Z.logs if n.startswith(f"{prefix}{round(cap * 100)}_{cond}_"))

    def J(Z, n, T):
        return sum(Z.z[f"{n}/{s}/A/fine"][Z.ticks(n, s, T)].sum(0) for s in ("s03", "s06"))

    rows, summary = [], {}
    for TI in (5, 10):
        for oname, (src, known) in OFFSETS.items():
            plan = f"ident 6x{TI}s + offset {oname} 6x10s"
            ok, falls_n, walk = True, [], []
            for cond in "n0":
                for true in CAPS:
                    ident = logs(dev, "pcap", true, cond)
                    oz = dev if src == "dev" else d97
                    offp = logs(oz, "pcap" if src == "dev" else "cap", known, cond)
                    assert len(ident) >= 12 and len(offp) >= 6, (plan, true, cond, len(ident), len(offp))
                    JI = {n: J(dev, n, TI) for n in ident}
                    JO = {n: J(oz, n, 10) for n in offp}
                    FI = {n: dev.falls([n], TI) for n in ident}
                    FO = {n: oz.falls([n], 10) for n in offp}
                    miss = cls_ok = 0
                    fw, ws, errs = [], [], []
                    for _ in range(M):
                        ti = list(rng.choice(ident, 6, replace=False))
                        pool = [n for n in offp if n not in ti]
                        to = list(rng.choice(pool, 6, replace=False))
                        raw = caps[int(np.argmin(sum(JI[n] for n in ti)))]
                        off = caps[int(np.argmin(sum(JO[n] for n in to)))]
                        c = round(raw - (off - known), 2)
                        lo = round(max(c - DOWN, FLOOR), 2)
                        miss += (true < lo - TOL - 1e-9) or (true > lo + WIDTH + TOL + 1e-9)
                        cls_ok += dev.decide(ti, TI, "A")[0] == "cap"
                        fw.append(sum(FI[n][0] for n in ti) + sum(FO[n][0] for n in to))
                        ws.append(sum(FI[n][2] for n in ti) + sum(FO[n][2] for n in to))
                        errs.append(c - true)
                    mr, cr = miss / M, cls_ok / M
                    ok &= mr <= 0.01 and cr >= 0.99
                    if cond == "n":
                        falls_n.append(np.mean(fw))
                    walk.append(np.mean(ws))
                    rows.append(f"|{plan}|{true:.2f} · {cond}|{np.mean(errs):+.3f} ({np.std(errs):.3f})|{100 * mr:.1f}%|{100 * cr:.1f}%|"
                                f"{np.mean(fw):.1f}|{np.mean(ws):.0f}|")
            summary[plan] = (ok, float(np.mean(falls_n)), float(np.mean(walk)))
    print("|계획|상한 · 조건|크기 오차 평균 (표준편차)|0.035 넘게 벗어남|종류 상한|세션당 걷기 낙상|걷는 시간 (초)|")
    print("|---|---|---:|---:|---:|---:|---:|")
    print("\n".join(rows))
    print()
    print("|계획|자격|교란 세션당 걷기 낙상|걷는 시간 (초)|")
    print("|---|---|---:|---:|")
    for plan, (ok, f, w) in summary.items():
        print(f"|{plan}|{'있음' if ok else '없음'}|{f:.1f}|{w:.0f}|")
    good = sorted((f, w, p) for p, (ok, f, w) in summary.items() if ok)
    print()
    print(f"SELECTED {good[0][2]}" if good else "SELECTED NONE")


if __name__ == "__main__":
    main()
