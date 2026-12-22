"""Design 109 (registered): early handover on residual evidence. The student walks the identification as in design 104 (fixed-range
ensemble, 0.9/1.2 m/s, 6 logs x 10 s, model F, class rule ACCEPT 0.998, MARGIN 1.05, "none" only at the end). Rule E (new):
  - the student's decision is final only if it is "cap" (at its decision block) or "none" (at the end of the walk);
  - handover to the planner at the earliest of: the first walking fall (design 104), the evidence trigger, or a student class decision
    that is not "cap"/"none" (ALL or a leg; at its decision row, or at the end of the walk when the rule runs to the end);
  - evidence trigger (setting T, a, m): at the first 50-tick block with at least T scored rows whose best hypothesis is ALL or a leg,
    with J_best / J_none < a and (min J of the other families) / J_best >= m (the design-72 running quantities, d102_dev.Steps).
  - The planner then walks the design-97 identification from a fresh start (0.3/0.6 m/s, 6 logs x 5 s, model main, design-72
    thresholds); its decision is final.
Modes:
  dev  FREE.npz CAP.npz PLANNER.npz [M]: grid T {50,100,150} x a {0.998,0.95,0.90,0.85,0.80} x m {1.05,1.10,1.20,1.50}; constraint
       evidence handovers <= 1 % of fault-free sets per condition and of cap sets per cap and condition; among those, the setting with
       the highest minimum (over leg and condition) share of leg sets whose student part has no walking fall, then the lowest mean
       walking falls before the final decision, then smaller T, larger m, smaller a. Prints SELECTED T a m or SELECTED NONE.
  test "T a m" FREE.npz CAP.npz PLANNER.npz [M]: criteria E1-E4 on fresh logs (see design doc), and the design-104 rule on the same
       logs (recorded only).
Sets: M random 6-log sets per group and condition (student) and 6 of 12 planner logs (rng 109). Groups: none, legFL0, legRR0 (FREE),
pcap30/33/36/43 (CAP), planner pFL0, pRR0 and (test only) pnone. D109_PREFIX="a=b,..." renames prefixes (smoke test only). Usage (simdist image): d109_handover.py dev|test ..."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores  # noqa: E402
from d102_dev import Steps  # noqa: E402
from d104_handover import PLANNER, STUDENT, TP, TS, curve, decide_at, walk  # noqa: E402

LEGISH = ("ALL", "FL", "FR", "RL", "RR")
CAPS = ("pcap30", "pcap33", "pcap36", "pcap43")
GRID = [(T, a, m) for T in (50, 100, 150) for a in (0.998, 0.95, 0.90, 0.85, 0.80) for m in (1.05, 1.10, 1.20, 1.50)]


class Student:
    """Per-set quantities of the student walk that do not depend on the trigger setting."""

    def __init__(self, SS, F, names):
        st = SS.run(names, TS)
        self.b, self.r, self.mg, self.cnt = st
        self.k, self.i = decide_at(SS, st, *STUDENT)
        self.w, self.s, self.ow, self.os = curve(F, names, TS)
        self.first = int(np.argmax(self.w >= 1)) if (self.w >= 1).any() else None
        self.legish = np.array([SS.fam[x] in LEGISH for x in self.b])

    def trigger(self, T, a, m):
        t = self.legish & (self.r < a) & (self.mg >= m) & (self.cnt >= T)
        return int(self.cnt[int(np.argmax(t))]) - 1 if t.any() else None

    def rule_e(self, setting):
        """(final student class or None on handover, reason, walking falls of the student part, settling falls, row)."""
        ev = []
        if self.first is not None:
            ev.append((self.first, 1, "fall"))
        if setting is not None:
            t = self.trigger(*setting)
            if t is not None:
                ev.append((t, 0, "evidence"))
        if self.k not in ("cap", "none"):
            ev.append((self.i if self.i is not None else len(self.w) - 1, 2, "class"))
        h = min(ev) if ev else None
        if self.k == "cap" and self.i is not None and (h is None or self.i < h[0]):
            return "cap", "student", int(self.w[self.i]), int(self.s[self.i]), self.i
        if h is None:
            return self.k, "student", self.ow, self.os, len(self.w) - 1
        return None, h[2], int(self.w[h[0]]), int(self.s[h[0]]), h[0]

    def rule_104(self):
        """Design 104: (final student class or None on handover, walking falls of the student part)."""
        if self.first is None or (self.i is not None and self.i < self.first):
            return self.k, (int(self.w[self.i]) if self.i is not None else self.ow)
        return None, int(self.w[self.first])


REMAP = dict(kv.split("=") for kv in filter(None, __import__("os").environ.get("D109_PREFIX", "").split(",")))  # smoke test only


def logs(F, prefix, cond):
    prefix = REMAP.get(prefix, prefix)
    Lg = sorted(n for n in F.logs if n.startswith(f"{prefix}_{cond}_"))
    assert len(Lg) >= 12, (prefix, cond, len(Lg))
    return Lg


def planner_part(SP, FP, names):
    kp, wp, _, owp, _, _, ip = walk(SP, FP, names, TP, PLANNER)
    return kp, (int(wp[ip]) if ip is not None else owp)


def build(FS, FC, FP, M, test):
    SS, SC, SP = Steps(FS), Steps(FC), Steps(FP)
    rng = np.random.default_rng(109)
    sets = {}
    for g in ("none", "legFL0", "legRR0"):
        for c in "n0":
            Lg = logs(FS, g, c)
            pl = logs(FP, {"legFL0": "pFL0", "legRR0": "pRR0", "none": "pnone"}[g], c) if (g != "none" or test) else None
            sets[(g, c)] = [(Student(SS, FS, list(rng.choice(Lg, 6, replace=False))),
                             planner_part(SP, FP, list(rng.choice(pl, 6, replace=False))) if pl else None) for _ in range(M)]
    for g in CAPS:
        for c in "n0":
            Lg = logs(FC, g, c)
            sets[(g, c)] = [(Student(SC, FC, list(rng.choice(Lg, 6, replace=False))), None) for _ in range(M)]
    return sets


def evaluate(sets, setting):
    """Per group and condition: evidence handover share, fall handover share, zero-student-fall share, final classes, falls."""
    out = {}
    for key, L in sets.items():
        ev = fa = zero = 0
        fin, fb, fs = {}, [], []
        for st, pp in L:
            k, why, f, sf, _ = st.rule_e(setting)
            ev += why == "evidence"
            fa += why == "fall"
            zero += f == 0
            if k is None:
                if pp is None:
                    k2, p = "handover", 0
                else:
                    k2, p = pp
            else:
                k2, p = k, 0
            fin[k2] = fin.get(k2, 0) + 1
            fb.append(f + p)
            fs.append(f)
        n = len(L)
        out[key] = dict(ev=ev / n, fall=fa / n, zero=zero / n, fin={k: v / n for k, v in fin.items()}, falls=float(np.mean(fb)),
                        fmax=int(max(fb)), student_falls=float(np.mean(fs)))
    return out


def dist(d):
    return ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(d.items(), key=lambda x: -x[1]))


def dev(FS, FC, FP, M):
    sets = build(FS, FC, FP, M, test=False)
    legs = [("legFL0", c) for c in "n0"] + [("legRR0", c) for c in "n0"]
    print("|T (행) · a · m|증거 넘김 최대: 고장 없음 · 상한|다리 묶음 중 학생 낙상 0 비율 (최소)|판정 전 걷기 낙상 평균 (다리 평균)|제약|")
    print("|---|---:|---:|---:|---|")
    good = []
    for T, a, m in GRID:
        o = evaluate(sets, (T, a, m))
        evf = max(o[("none", c)]["ev"] for c in "n0")
        evc = max(o[(g, c)]["ev"] for g in CAPS for c in "n0")
        zmin = min(o[k]["zero"] for k in legs)
        fb = float(np.mean([o[k]["falls"] for k in legs]))
        ok = evf <= 0.01 and evc <= 0.01
        print(f"|{T} · {a} · {m}|{100 * evf:.1f}% · {100 * evc:.1f}%|{100 * zmin:.0f}%|{fb:.2f}|{'만족' if ok else '불만족'}|")
        if ok:
            good.append((-zmin, fb, T, -m, a))
    base = evaluate(sets, None)
    print("\n설계 104 규칙(증거 넘김 없음, 학생의 다리 판정도 넘김) 다리 묶음 중 학생 낙상 0 비율: " +
          ", ".join(f"{k[0]} {k[1]} {100 * base[k]['zero']:.0f}%" for k in legs))
    if not good:
        print("\nSELECTED NONE")
        return
    _, _, T, mm, a = sorted(good)[0]
    o = evaluate(sets, (T, a, -mm))
    print(f"\n고른 설정 T {T} · a {a} · m {-mm}")
    print("|무리 · 조건|증거 넘김|낙상 넘김|학생 낙상 0|최종 판정|판정 전 걷기 낙상 평균 [최대]|")
    print("|---|---:|---:|---:|---|---:|")
    for k in sorted(o):
        x = o[k]
        print(f"|{k[0]} · {k[1]}|{100 * x['ev']:.1f}%|{100 * x['fall']:.1f}%|{100 * x['zero']:.0f}%|{dist(x['fin'])}|{x['falls']:.2f} [{x['fmax']}]|")
    print(f"\nSELECTED {T} {a} {-mm}")


def test(setting, FS, FC, FP, M):
    sets = build(FS, FC, FP, M, test=True)
    o = evaluate(sets, setting)
    print(f"설정 T {setting[0]} · a {setting[1]} · m {setting[2]}, 무작위 묶음 {M}개")
    print("\n|무리 · 조건|증거 넘김|낙상 넘김|학생 낙상 0|최종 판정|판정 전 걷기 낙상 평균 [최대]|학생 몫 낙상 평균|")
    print("|---|---:|---:|---:|---|---:|---:|")
    for k in sorted(o):
        x = o[k]
        print(f"|{k[0]} · {k[1]}|{100 * x['ev']:.1f}%|{100 * x['fall']:.1f}%|{100 * x['zero']:.0f}%|{dist(x['fin'])}|"
              f"{x['falls']:.2f} [{x['fmax']}]|{x['student_falls']:.2f}|")
    e1 = e2 = e3 = e4 = True
    for leg in ("FL", "RR"):
        for c in "n0":
            x = o[(f"leg{leg}0", c)]
            e1 &= x["zero"] >= 0.75 and x["student_falls"] <= 0.25 and x["falls"] <= 3
            e2 &= x["fin"].get(leg, 0) >= 0.95 and x["fin"].get("cap", 0) <= 0.01
    for c in "n0":
        x = o[("none", c)]
        e3 &= x["ev"] <= 0.01
        e4 &= x["fin"].get("none", 0) >= 0.99
        for g in CAPS:
            y = o[(g, c)]
            e3 &= y["ev"] <= 0.01
            e4 &= y["fin"].get("none", 0) <= 0.01
    YN = {True: "만족", False: "불만족"}
    print(f"\nE1 {YN[e1]} · E2 {YN[e2]} · E3 {YN[e3]} · E4 {YN[e4]}")
    print("\n적기만 함 · 같은 로그에서 설계 104 규칙 (첫 낙상에서만 넘김, 학생의 다리·ALL 판정은 최종)")
    print("|다리 · 조건|넘김|최종 판정|판정 전 걷기 낙상 평균|학생 낙상 0|")
    print("|---|---:|---|---:|---:|")
    for leg in ("FL", "RR"):
        for c in "n0":
            ho, fin, fb, zero = 0, {}, [], 0
            for st, pp in sets[(f"leg{leg}0", c)]:
                k, f = st.rule_104()
                if k is None:
                    ho += 1
                    k, p = pp
                else:
                    p = 0
                fin[k] = fin.get(k, 0) + 1
                fb.append(f + p)
                zero += f == 0
            n = len(fb)
            print(f"|{leg} K_p 0 · {c}|{100 * ho / n:.0f}%|{dist({k: v / n for k, v in fin.items()})}|{np.mean(fb):.2f}|{100 * zero / n:.0f}%|")
    print(f"\nVERDICT {'PASS' if e1 and e2 and e3 and e4 else 'FAIL'}")


def main():
    mode = sys.argv[1]
    if mode == "dev":
        FS, FC, FP = (Scores(p) for p in sys.argv[2:5])
        dev(FS, FC, FP, int(sys.argv[5]) if len(sys.argv) > 5 else 2000)
    else:
        T, a, m = sys.argv[2].split()
        FS, FC, FP = (Scores(p) for p in sys.argv[3:6])
        test((int(T), float(a), float(m)), FS, FC, FP, int(sys.argv[6]) if len(sys.argv) > 6 else 2000)


if __name__ == "__main__":
    main()
