"""Design 110 (registered): early handover with a leg-versus-rest evidence trigger and a fall-precursor alarm (rule E2).
Same as design 109 (d109_handover.py rule E) except the signal:
  - evidence trigger v2 (T, a, m): first 50-tick block with at least T scored rows where J_L / J_none < a and J_R / J_L >= m,
    J_L = min J over the ALL and leg hypotheses, J_R = min J over the none and cap hypotheses (design 109 compared the best
    hypothesis with every other family, so ALL and the true leg blocked each other);
  - precursor alarm (p): first scored row whose precursor probability (d110_precursor.py) is >= p (p = 0 means off). An alarm counts
    as a handover before the fall only if the first walking fall is at least LEAD = 10 control ticks later in the same log slot;
    otherwise the fall still happens (handover at the fall).
Handover at the earliest of: first walking fall, evidence trigger, precursor alarm, a student ALL/leg decision. The student's decision
is final only for "cap" (at its block) or "none" (at the end). The planner part is design 104/109 unchanged.
Modes:
  dev  "FREE1.npz,FREE2.npz" "CAP1.npz,CAP2.npz" "PLAN1.npz,PLAN2.npz" "PREC1.npz,PREC2.npz" [M]
       logs of several runs are pooled per group (scores merged); grid T {50,100} x a {0.95,0.90,0.85,0.80,0.70}
       x m {1.02,1.05,1.08,1.10,1.15} x p {0 (off), 0.95, 0.90, 0.80, 0.70}; constraint (evidence + precursor) handovers
       <= 1 % of fault-free sets per condition and of cap sets per cap and condition; choose the highest minimum share of leg sets
       with no student walking fall, then lowest mean walking falls before the final decision, then p off before on, smaller T,
       larger m, smaller a, larger p. Prints SELECTED T a m p or SELECTED NONE.
  test "T a m p" FREE.npz CAP.npz PLANNER.npz PREC.npz [M]: criteria E1-E4 (as design 109), plus recorded: the same rule with the
       precursor off and with the evidence trigger off, and the design-104 and design-109 rules on the same logs.
Usage (simdist image): d110_handover.py dev|test ..."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores  # noqa: E402
from d102_dev import SLOTS, Steps  # noqa: E402
from d104_handover import PLANNER, STUDENT, TP, TS, curve, decide_at, walk  # noqa: E402

LEGISH = ("ALL", "FL", "FR", "RL", "RR")
CAPS = ("pcap30", "pcap33", "pcap36", "pcap43")
LEAD = 10
GRID = [(T, a, m, p) for T in (50, 100) for a in (0.95, 0.90, 0.85, 0.80, 0.70) for m in (1.02, 1.05, 1.08, 1.10, 1.15)
        for p in (0.0, 0.95, 0.90, 0.80, 0.70)]


def merged(paths):
    S = [Scores(p) for p in paths.split(",")]
    base = S[0]
    for o in S[1:]:
        assert list(o.names) == list(base.names) and np.allclose(o.caps, base.caps)
        assert not set(o.logs) & set(base.logs)
        base.z.update(o.z)
        base.logs = sorted(set(base.logs) | set(o.logs))
    return base


def prec(paths):
    P = {}
    for p in paths.split(","):
        with np.load(p) as z:
            P.update({k: z[k] for k in z.files})
    return P


class Student:
    def __init__(self, SS, F, names, P):
        st = SS.run(names, TS)
        self.b, self.r, self.mg, self.cnt = st
        self.k, self.i = decide_at(SS, st, *STUDENT)
        self.w, self.s, self.ow, self.os = curve(F, names, TS)
        self.first = int(np.argmax(self.w >= 1)) if (self.w >= 1).any() else None
        self.legish_best = np.array([SS.fam[x] in LEGISH for x in self.b])
        L = np.array([f in LEGISH for f in SS.fam])
        parts = [SS.blocks(n, sp, TS) for n in names for sp in SLOTS]
        cum = np.cumsum(np.concatenate([p[0] for p in parts]), 0)
        JL, JR, JN = cum[:, L].min(1), cum[:, ~L].min(1), cum[:, SS.none]
        self.rl, self.mr = JL / JN, JR / JL
        prob, tick, seg = [], [], []
        for si, (n, sp) in enumerate((n, sp) for n in names for sp in SLOTS):
            t = F.z[f"{n}/{sp}/tick"][F.ticks(n, sp, TS)]
            q = P[f"{n}/{sp}"]
            prob.append(q[np.minimum(t, len(q) - 1)]); tick.append(t); seg.append(np.full(len(t), si))
        self.prob, self.tick, self.seg = np.concatenate(prob), np.concatenate(tick), np.concatenate(seg)

    def trigger(self, T, a, m):
        if a <= 0:
            return None
        t = (self.rl < a) & (self.mr >= m) & (self.cnt >= T)
        return int(self.cnt[int(np.argmax(t))]) - 1 if t.any() else None

    def trigger109(self, T, a, m):
        t = self.legish_best & (self.r < a) & (self.mg >= m) & (self.cnt >= T)
        return int(self.cnt[int(np.argmax(t))]) - 1 if t.any() else None

    def alarm(self, p):
        if p <= 0:
            return None
        hit = self.prob >= p
        if not hit.any():
            return None
        ra = int(np.argmax(hit))
        f = self.first
        if f is not None and ra <= f:
            if self.seg[ra] == self.seg[f] and self.tick[f] - self.tick[ra] < LEAD:
                return None  # too late to stop: the fall still happens
        return ra

    def rule(self, T, a, m, p, v109=False):
        ev = []
        if self.first is not None:
            ev.append((self.first, 1, "fall"))
        t = self.trigger109(T, a, m) if v109 else self.trigger(T, a, m)
        if t is not None:
            ev.append((t, 0, "evidence"))
        ra = self.alarm(p)
        if ra is not None:
            ev.append((ra, 0, "precursor"))
        if self.k not in ("cap", "none"):
            ev.append((self.i if self.i is not None else len(self.w) - 1, 2, "class"))
        h = min(ev) if ev else None
        if self.k == "cap" and self.i is not None and (h is None or self.i < h[0]):
            return "cap", "student", int(self.w[self.i])
        if h is None:
            return self.k, "student", self.ow
        return None, h[2], int(self.w[h[0]])

    def rule_104(self):
        if self.first is None or (self.i is not None and self.i < self.first):
            return self.k, (int(self.w[self.i]) if self.i is not None else self.ow)
        return None, int(self.w[self.first])


def logs(F, prefix, cond):
    Lg = sorted(n for n in F.logs if n.startswith(f"{prefix}_{cond}_"))
    assert len(Lg) >= 12, (prefix, cond, len(Lg))
    return Lg


def planner_part(SP, FP, names):
    kp, wp, _, owp, _, _, ip = walk(SP, FP, names, TP, PLANNER)
    return kp, (int(wp[ip]) if ip is not None else owp)


def build(FS, FC, FP, P, M, need_pnone):
    SS, SC, SP = Steps(FS), Steps(FC), Steps(FP)
    rng = np.random.default_rng(110)
    sets = {}
    for g in ("none", "legFL0", "legRR0"):
        for c in "n0":
            Lg = logs(FS, g, c)
            pg = {"legFL0": "pFL0", "legRR0": "pRR0", "none": "pnone"}[g]
            pl = logs(FP, pg, c) if (g != "none" or need_pnone) else None
            sets[(g, c)] = [(Student(SS, FS, list(rng.choice(Lg, 6, replace=False)), P),
                             planner_part(SP, FP, list(rng.choice(pl, 6, replace=False))) if pl else None) for _ in range(M)]
    for g in CAPS:
        for c in "n0":
            Lg = logs(FC, g, c)
            sets[(g, c)] = [(Student(SC, FC, list(rng.choice(Lg, 6, replace=False)), P), None) for _ in range(M)]
    return sets


def evaluate(sets, setting, kind="e2"):
    out = {}
    for key, L in sets.items():
        sig = fa = zero = 0
        fin, fb, fs = {}, [], []
        for st, pp in L:
            if kind == "104":
                k, f = st.rule_104()
                why = "fall" if k is None else "student"
            else:
                k, why, f = st.rule(*setting, v109=(kind == "109"))
            sig += why in ("evidence", "precursor")
            fa += why == "fall"
            zero += f == 0
            if k is None:
                k2, p = pp if pp is not None else ("handover", 0)
            else:
                k2, p = k, 0
            fin[k2] = fin.get(k2, 0) + 1
            fb.append(f + p)
            fs.append(f)
        n = len(L)
        out[key] = dict(sig=sig / n, fall=fa / n, zero=zero / n, fin={k: v / n for k, v in fin.items()}, falls=float(np.mean(fb)),
                        fmax=int(max(fb)), student_falls=float(np.mean(fs)))
    return out


def dist(d):
    return ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(d.items(), key=lambda x: -x[1]))


LEGS = [("legFL0", c) for c in "n0"] + [("legRR0", c) for c in "n0"]


def table(o, title):
    print(f"\n{title}")
    print("|무리 · 조건|신호 넘김|낙상 넘김|학생 낙상 0|최종 판정|판정 전 걷기 낙상 평균 [최대]|학생 몫 낙상 평균|")
    print("|---|---:|---:|---:|---|---:|---:|")
    for k in sorted(o):
        x = o[k]
        print(f"|{k[0]} · {k[1]}|{100 * x['sig']:.1f}%|{100 * x['fall']:.1f}%|{100 * x['zero']:.0f}%|{dist(x['fin'])}|"
              f"{x['falls']:.2f} [{x['fmax']}]|{x['student_falls']:.2f}|")


def dev(FS, FC, FP, P, M):
    sets = build(FS, FC, FP, P, M, need_pnone=False)
    print("|T · a · m · p|신호 넘김 최대: 고장 없음 · 상한|다리 묶음 학생 낙상 0 (최소)|판정 전 걷기 낙상 (다리 평균)|제약|")
    print("|---|---:|---:|---:|---|")
    good = []
    for T, a, m, p in GRID:
        o = evaluate(sets, (T, a, m, p))
        sf = max(o[("none", c)]["sig"] for c in "n0")
        sc = max(o[(g, c)]["sig"] for g in CAPS for c in "n0")
        zmin = min(o[k]["zero"] for k in LEGS)
        fb = float(np.mean([o[k]["falls"] for k in LEGS]))
        ok = sf <= 0.01 and sc <= 0.01
        print(f"|{T} · {a} · {m} · {p}|{100 * sf:.1f}% · {100 * sc:.1f}%|{100 * zmin:.0f}%|{fb:.2f}|{'만족' if ok else '불만족'}|")
        if ok:
            good.append((-zmin, fb, p > 0, T, -m, a, -p))
    if not good:
        print("\nSELECTED NONE")
        return
    _, _, _, T, mm, a, pp = sorted(good)[0]
    table(evaluate(sets, (T, a, -mm, -pp)), f"고른 설정 T {T} · a {a} · m {-mm} · p {-pp}")
    print(f"\nSELECTED {T} {a} {-mm} {-pp}")


def test(setting, FS, FC, FP, P, M):
    sets = build(FS, FC, FP, P, M, need_pnone=True)
    o = evaluate(sets, setting)
    table(o, f"설정 T {setting[0]} · a {setting[1]} · m {setting[2]} · p {setting[3]}, 무작위 묶음 {M}개")
    e1 = e2 = e3 = e4 = True
    for leg in ("FL", "RR"):
        for c in "n0":
            x = o[(f"leg{leg}0", c)]
            e1 &= x["zero"] >= 0.75 and x["student_falls"] <= 0.25 and x["falls"] <= 3
            e2 &= x["fin"].get(leg, 0) >= 0.95 and x["fin"].get("cap", 0) <= 0.01
    for c in "n0":
        x = o[("none", c)]
        e3 &= x["sig"] <= 0.01
        e4 &= x["fin"].get("none", 0) >= 0.99
        for g in CAPS:
            y = o[(g, c)]
            e3 &= y["sig"] <= 0.01
            e4 &= y["fin"].get("none", 0) <= 0.01
    YN = {True: "만족", False: "불만족"}
    print(f"\nE1 {YN[e1]} · E2 {YN[e2]} · E3 {YN[e3]} · E4 {YN[e4]}")
    T, a, m, p = setting
    table(evaluate(sets, (T, a, m, 0.0)), "적기만 함 · 전조 끔 (증거 신호만)")
    table(evaluate(sets, (T, 0.0, m, p)), "적기만 함 · 증거 신호 끔 (전조만)")
    table(evaluate(sets, (50, 0.8, 1.1, 0.0), kind="109"), "적기만 함 · 설계 109 규칙 (T 50, a 0.8, m 1.1)")
    table(evaluate(sets, None, kind="104"), "적기만 함 · 설계 104 규칙")
    print(f"\nVERDICT {'PASS' if e1 and e2 and e3 and e4 else 'FAIL'}")


def main():
    if sys.argv[1] == "dev":
        FS, FC, FP = (merged(p) for p in sys.argv[2:5])
        dev(FS, FC, FP, prec(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) > 6 else 2000)
    else:
        T, a, m, p = sys.argv[2].split()
        FS, FC, FP = (merged(x) for x in sys.argv[3:6])
        test((int(T), float(a), float(m), float(p)), FS, FC, FP, prec(sys.argv[6]), int(sys.argv[7]) if len(sys.argv) > 7 else 2000)


if __name__ == "__main__":
    main()
