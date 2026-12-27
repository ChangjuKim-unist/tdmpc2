"""Design 112 (registered): the student decides the paralysed leg itself (rule D) with model L (d112_extract.py: model F refitted with
student leg-paralysis calibration walks), and the leg's teacher walks from the next control tick.
Rule D (T, a, m), cumulative over the session's logs in order (s03 then s06 of each log), 25-tick blocks of scored rows:
  the first block end with at least T scored rows where, for the best leg hypothesis b (lowest cumulative J among the 16 leg
  hypotheses FR/FL/RR/RL x K_p 0, 0.25, 0.5, 0.75), J_b / J_none < a and min J over every other family (none, cap, ALL, the
  three other legs) / J_b >= m. Decision = the leg of b; the switch row is the block's last scored log tick + 1 in that slot.
Leg cells are scored per log (session = the first log after the fault; no decision within its two slots = no decision). Fault-free
and cap cells are scored on M random 6-log sets per cell (rng 112): a set is a false leg decision if rule D fires anywhere in it.
Modes:
  dev  SCORES[,SCORES...] [M]: grid T {25,50,75,100} x a {0.99,0.98,0.95,0.90,0.85} x m {1.02,1.05,1.08,1.10,1.15,1.20} on
       model L. Constraints: leg decisions in <= 1 % of fault-free sets per condition and of cap sets per cap and condition; in
       every leg cell the right leg in >= 95 % of logs. Choose the highest minimum (over leg cells) share of logs decided right
       with no walking fall before the decision, then the lower mean falls before the decision, then the earlier mean decision,
       then larger m, smaller a, larger T. Prints SELECTED T a m or SELECTED NONE.
  test "T a m" SCORES[,SCORES...] SWITCH.txt [M]: criteria L1-L3 on model L, recorded rows (models C and F with the same
       setting), and SWITCH.txt (NAME LEG SW03 SW06 for every right decision; SW = first teacher row, -1 never, 0 whole slot).
Design 131: D131_MODEL = the decision model of test mode (default L; C = leg hypotheses fitted only on that leg's walks): L1-L3 and
SWITCH.txt come from it, the other two models are recorded with the same setting.
Design 133: D133_DEV_MODELS = the models of dev mode, in order of preference (default "L" = design 112). The grid and constraints run
on each model; the model whose chosen setting has the best key (the design-112 order: higher minimum right-without-fall share, lower
mean falls, earlier decision, then larger m, smaller a, larger T) is chosen, ties to the earlier model. Prints SELECTED_MODEL X
(or NONE) before SELECTED T a m.
Design 137: D137_SEED_TAGS (see seed_tags) keeps the cells of several development nuisances apart (default off = design 112).
Usage (simdist image): d112_trigger.py dev|test ..."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import cls  # noqa: E402
from d110_handover import merged  # noqa: E402

LEGS = ("FR", "FL", "RR", "RL")
SLOTS = ("s03", "s06")
BLOCK, LIMIT, RIGHT, ZERO, FALLS = 25, 0.01, 0.95, 0.75, 0.25
GRID = [(T, a, m) for T in (25, 50, 75, 100) for a in (0.99, 0.98, 0.95, 0.90, 0.85)
        for m in (1.02, 1.05, 1.08, 1.10, 1.15, 1.20)]


class Series:
    def __init__(self, Z, rep):
        self.Z, self.rep, self.cache = Z, rep, {}
        self.fam = np.array([cls(h) for h in Z.names])
        self.none = Z.names.index("none")
        self.legidx = np.nonzero(np.isin(self.fam, LEGS))[0]

    def blocks(self, n, s):
        if (n, s) not in self.cache:
            X, t = self.Z.z[f"{n}/{s}/{self.rep}/coarse"], self.Z.z[f"{n}/{s}/tick"]
            idx = list(range(0, len(X), BLOCK))
            self.cache[(n, s)] = (np.array([X[i:i + BLOCK].sum(0, dtype=np.float64) for i in idx]).reshape(-1, X.shape[1]),
                                  np.array([len(X[i:i + BLOCK]) for i in idx], np.int64),
                                  [(s, int(t[min(i + BLOCK, len(X)) - 1])) for i in idx])
        return self.cache[(n, s)]

    def run(self, names):
        """Per block end over the logs in order: scored rows so far, J_b / J_none, margin, leg of b, (log index, slot, last tick)."""
        parts = [(k, self.blocks(n, s)) for k, n in enumerate(names) for s in SLOTS]
        cum = np.cumsum(np.concatenate([p[0] for _, p in parts]), 0)
        cnt = np.cumsum(np.concatenate([p[1] for _, p in parts]))
        pos = [(k, s, t) for k, p in parts for s, t in p[2]]
        b = self.legidx[cum[:, self.legidx].argmin(1)]
        JL = cum[np.arange(len(b)), b]
        fb = self.fam[b]
        other = np.where(self.fam[None, :] != fb[:, None], cum, np.inf).min(1)
        return cnt, JL / cum[:, self.none], other / JL, fb, pos


def first(st, T, a, m):
    cnt, r, mg = st[:3]
    hit = (cnt >= T) & (r < a) & (mg >= m)
    return int(np.argmax(hit)) if hit.any() else None


def seed_tags():
    """Design 137: D137_SEED_TAGS = "LO-HI:TAG,..." (default empty) relabels the condition of logs whose seed (last name field) lies in
    [LO, HI] as TAG, so that development data from several nuisances keep separate cells (constraints and the key apply per cell)."""
    out = []
    for x in filter(None, os.environ.get("D137_SEED_TAGS", "").split(",")):
        r, t = x.split(":")
        lo, hi = r.split("-")
        out.append((int(lo), int(hi), t))
    return out


def groups(Z):
    tags = seed_tags()
    g = {}
    for n in Z.logs:
        c = n.split("_")[1]
        for lo, hi, t in tags:
            if lo <= int(n.split("_")[-1]) <= hi:
                c = t
        g.setdefault((n.split("_")[0], c), []).append(n)
    return {k: sorted(v) for k, v in g.items()}


def leg_log(Z, st, name, T, a, m):
    """(decided leg or None, walking falls before the decision, walking seconds at the decision, slot, last tick)."""
    k = first(st, T, a, m)
    f = {s: Z.z[f"{name}/{s}/fall"] for s in SLOTS}
    w = {s: Z.z[f"{name}/{s}/walk"] for s in SLOTS}
    if k is None:
        return None, int(f["s03"][-1] + f["s06"][-1]), float((w["s03"][-1] + w["s06"][-1]) / 50), None, None
    _, s, t = st[4][k]
    if s == "s03":
        return str(st[3][k]), int(f["s03"][t]), float(w["s03"][t] / 50), s, t
    return str(st[3][k]), int(f["s03"][-1] + f["s06"][t]), float((w["s03"][-1] + w["s06"][t]) / 50), s, t


class Data:
    def __init__(self, paths, rep, M):
        self.Z = merged(paths)
        self.S = Series(self.Z, rep)
        G = groups(self.Z)
        self.leg = {k: v for k, v in G.items() if k[0].startswith("leg")}
        self.free = {k: v for k, v in G.items() if k[0] == "none" or k[0].startswith("pcap")}
        rng = np.random.default_rng(112)
        self.sets = {k: [list(rng.choice(v, 6, replace=False)) for _ in range(M)] for k, v in sorted(self.free.items())}
        self.legst = {n: self.S.run([n]) for v in self.leg.values() for n in v}
        self.setst = {k: [self.S.run(L6)[:3] for L6 in v] for k, v in self.sets.items()}

    def false_share(self, k, T, a, m):
        return float(np.mean([first(st, T, a, m) is not None for st in self.setst[k]]))

    def leg_rows(self, k, T, a, m):
        true = k[0][3:5]
        return [(n, true) + leg_log(self.Z, self.legst[n], n, T, a, m) for n in self.leg[k]]


def summary(rows):
    right = np.mean([r[2] == r[1] for r in rows])
    zero = np.mean([r[2] == r[1] and r[3] == 0 for r in rows])
    nofall = np.mean([r[3] == 0 for r in rows])
    return right, zero, nofall, float(np.mean([r[3] for r in rows])), float(np.mean([r[4] for r in rows]))


def dev(paths, M):
    models = os.environ.get("D133_DEV_MODELS", "L").split()
    assert models and all(x in ("L", "C", "F") for x in models), models
    chosen = None
    for model in models:
        r = dev_one(paths, M, model)
        if r is not None and (chosen is None or r[0] < chosen[0]):
            chosen = (r[0], model, r[1], r[2])
    print()
    if chosen is None:
        print("SELECTED_MODEL NONE")
        print("SELECTED NONE")
        return
    _, model, (T, a, m), D = chosen
    print(f"고른 모델 {model} · 설정 T {T} · a {a} · m {m}")
    table(D, T, a, m)
    print(f"SELECTED_MODEL {model}")
    print(f"SELECTED {T} {a} {m}")


def dev_one(paths, M, model):
    """Design-112 grid on one model; returns (key, setting, Data) of the chosen setting or None."""
    D = Data(paths, model, M)
    print(f"\n## 모델 {model}")
    print("개발 로그:", ", ".join(f"{g}·{c} {len(v)}" for (g, c), v in sorted({**D.leg, **D.free}.items())))
    print("|T · a · m|다리 판정 (고장 없음 최대 · 상한 최대)|참 다리 최소|판정 전 낙상 없이 참 다리 최소|판정 전 낙상 평균|판정 시각 평균 (초)|제약|")
    print("|---|---:|---:|---:|---:|---:|---|")
    best = None
    for T, a, m in GRID:
        fr = {k: D.false_share(k, T, a, m) for k in D.free}
        ff = max(v for k, v in fr.items() if k[0] == "none")
        fc = max(v for k, v in fr.items() if k[0] != "none")
        sm = {k: summary(D.leg_rows(k, T, a, m)) for k in D.leg}
        rmin = min(v[0] for v in sm.values())
        zmin = min(v[1] for v in sm.values())
        fmean = float(np.mean([v[3] for v in sm.values()]))
        tmean = float(np.mean([v[4] for v in sm.values()]))
        ok = ff <= LIMIT and fc <= LIMIT and rmin >= RIGHT
        print(f"|{T} · {a} · {m}|{ff:.1%} · {fc:.1%}|{rmin:.0%}|{zmin:.0%}|{fmean:.2f}|{tmean:.2f}|{'만족' if ok else '불만족'}|")
        if ok:
            key = (-zmin, fmean, tmean, -m, a, -T)
            if best is None or key < best[0]:
                best = (key, (T, a, m))
    if best is None:
        print(f"모델 {model}: 제약을 지키는 설정 없음")
        return None
    T, a, m = best[1]
    print(f"모델 {model}: 고른 설정 T {T} · a {a} · m {m}")
    return best[0], best[1], D


def table(D, T, a, m):
    print("|무리 · 조건|로그|참 다리|틀린 다리|판정 없음|판정 전 낙상 없이 참 다리|판정 전 낙상 없음|판정 전 걷기 낙상 평균 [최대]|판정 시각 평균 [최대] (초)|")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    out = {}
    for k in sorted(D.leg):
        rows = D.leg_rows(k, T, a, m)
        out[k] = rows
        right, zero, nofall, fm, tm = summary(rows)
        wrong = [r[2] for r in rows if r[2] is not None and r[2] != r[1]]
        u, c = np.unique(wrong, return_counts=True) if wrong else ([], [])
        none = np.mean([r[2] is None for r in rows])
        print(f"|{k[0]} · {k[1]}|{len(rows)}|{right:.0%}|{', '.join(f'{x} {y}' for x, y in zip(u, c)) or '-'}|{none:.0%}|{zero:.0%}|"
              f"{nofall:.0%}|{fm:.2f} [{max(r[3] for r in rows)}]|{tm:.2f} [{max(r[4] for r in rows):.2f}]|")
    print()
    print("|무리 · 조건|로그|6개 묶음 중 다리 판정|다리 판정이 난 로그 (로그 하나만 볼 때)|")
    print("|---|---:|---:|---:|")
    for k in sorted(D.free):
        single = sum(first(D.S.run([n]), T, a, m) is not None for n in D.free[k])
        print(f"|{k[0]} · {k[1]}|{len(D.free[k])}|{D.false_share(k, T, a, m):.1%}|{single}|")
    print()
    return out


def test(setting, paths, switch_path, M):
    T, a, m = setting.split()
    T, a, m = int(T), float(a), float(m)
    model = os.environ.get("D131_MODEL", "L")
    assert model in ("L", "C", "F"), model
    D = Data(paths, model, M)
    print(f"설정 T {T} · a {a} · m {m}, 모델 {model}, 무작위 묶음 {M}개")
    rows = table(D, T, a, m)
    l1 = all(np.mean([r[3] == 0 for r in v]) >= ZERO and np.mean([r[3] for r in v]) <= FALLS for v in rows.values())
    l2 = all(np.mean([r[2] == r[1] for r in v]) >= RIGHT for v in rows.values())
    l3 = all(D.false_share(k, T, a, m) <= LIMIT for k in D.free)
    print(f"L1 {'만족' if l1 else '불만족'} · L2 {'만족' if l2 else '불만족'} · L3 {'만족' if l3 else '불만족'}")
    with open(switch_path, "w") as f:
        for v in rows.values():
            for n, true, leg, falls, sec, s, t in v:
                if leg == true:
                    f.write(f"{n} {leg} {t + 1 if s == 's03' else -1} {0 if s == 's03' else t + 1}\n")
    for rep, label in (("L", "적기만 함 · 모델 L (학생 다리 마비 보정 걷기로 맞춘 모형), 같은 설정"),
                       ("C", "적기만 함 · 모델 C (다리 가설만 그 다리 걷기로 맞춘 모형), 같은 설정"),
                       ("F", "적기만 함 · 모델 F (재보정 없음), 같은 설정")):
        if rep == model:
            continue
        print()
        print(label)
        R = Data(paths, rep, M)
        table(R, T, a, m)


def main():
    mode = sys.argv[1]
    if mode == "dev":
        dev(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
    elif mode == "test":
        test(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 2000)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
