"""Design 139 (registered): stand probe against the site's fault-free reference pose, with the walking rule D as backup.
Probe feature (d138_probe.feature, key P): the mean joint pose (4 legs x 3 joints, joint_pos = q - default pose, rad) over the last
ceil(n/2) rows of the first settling interval of slot s03. Reference R of a condition: the mean P over the first settling intervals of
slots s03 and s06 of the site's fault-free F_V calibration walks of that condition (vnom, 4 seeds -> 8 intervals). Per leg
E_leg = || P_leg - R_leg ||_2; rule Q(ta, tr): b = argmax E, fire if E_b >= ta and E_b >= tr x (second largest E); decision before
the walk (switch rows 0 0). Backup: a session the probe does not decide goes on to rule D (design 133, model L, T 50 a 0.85 m 1.02,
cumulative over its first-set logs, d112_trigger) as before.
References: D139_REFS = "COND=REF.json,..." (COND = the cell condition after D137_SEED_TAGS relabelling: n, 0, h1, h2; REF.json from
mode ref).
Modes (simdist image):
  ref OUT.json ROOT:GLOB[,GLOB] ... : the reference R from the listed fault-free calibration logs (s03 and s06);
  dev FEATS.json[,...] : grid ta {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5} x tr {1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0}; constraint:
       probe decisions <= 1 % of the logs of every non-leg cell (only); key: higher minimum right share of the probe over the leg cells,
       lower maximum false share, larger tr, larger ta. Prints SELECTED ta tr or SELECTED NONE;
  test "ta tr" "T a m" FEATS.json L.npz SWITCH.txt [M] : the probe + rule D backup per log on the leg cells (L1: walking falls before
       the decision, no-fall share >= 75 % and mean <= 0.25; L2: right >= 95 %), L3 on M random 6-log sets of every non-leg cell
       (rng 112, as d112_trigger; true ALL cells pall*: rng 139): a set is a false leg decision if the probe fires on its first log or
       rule D fires anywhere in it; <= 1 %), SWITCH.txt (probe: NAME LEG 0 0; rule D: the d112_trigger rows)."""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d138_probe as P1  # noqa: E402

LEGS = P1.LEGS
TA = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
TR = (1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
LIMIT, RIGHT, ZERO, FALLS = 0.01, 0.95, 0.75, 0.25


def refs():
    out = {}
    for x in filter(None, os.environ.get("D139_REFS", "").split(",")):
        c, p = x.split("=", 1)
        out[c] = np.array(json.loads(Path(p).read_text())["R"])
    return out


def cond_of(name):
    from d112_trigger import seed_tags
    c = name.split("_")[1]
    for lo, hi, t in seed_tags():
        if lo <= int(name.split("_")[-1]) <= hi:
            c = t
    return c


def energy(f, R):
    return np.linalg.norm(np.array(f["P"]) - R, axis=1)


def decide(f, R, ta, tr):
    E = energy(f, R)
    b = int(E.argmax())
    if E[b] >= ta and E[b] >= tr * max(float(np.sort(E)[-2]), 1e-9):
        return LEGS[b]
    return None


class Probe:
    def __init__(self, paths):
        self.F = P1.load(paths)
        self.R = refs()

    def dec(self, name, ta, tr):
        return decide(self.F[name], self.R[cond_of(name)], ta, tr)


def ref(out, specs):
    Ps, names = [], []
    for spec in specs:
        root, pats = spec.split(":", 1)
        for pat in pats.split(","):
            for d in sorted(glob.glob(os.path.join(root, pat))):
                if os.path.isfile(os.path.join(d, "finished.txt")):
                    for s in ("s03", "s06"):
                        Ps.append(np.array(P1.feature(d, s)["P"]))
                    names.append(os.path.basename(d))
    assert Ps, specs
    R = np.mean(Ps, 0)
    Path(out).write_text(json.dumps(dict(R=R.round(6).tolist(), logs=names, intervals=len(Ps))) + "\n")
    print(f"reference from {len(names)} logs ({len(Ps)} intervals) -> {out}: per-leg |R| " +
          " ".join(f"{LEGS[i]} {np.linalg.norm(R[i]):.3f}" for i in range(4)))


def dev(paths):
    pr = Probe(paths)
    G = P1.cells(pr.F)
    print("개발 로그:", ", ".join(f"{k[0]}·{k[1]} {len(v)}" for k, v in G.items()))
    print("기준 자세:", ", ".join(sorted(pr.R)))
    print("|ta · tr|맞는 다리 칸 최소 (서기 판정만)|다리 판정 (다리 아닌 칸 최대)|제약 (다리 아닌 칸 1%)|")
    print("|---|---:|---:|---|")
    best = None
    for ta in TA:
        for tr in TR:
            right = {k: float(np.mean([pr.dec(n, ta, tr) == k[0][3:5] for n in v])) for k, v in G.items() if P1.is_leg(k)}
            false = {k: float(np.mean([pr.dec(n, ta, tr) is not None for n in v])) for k, v in G.items() if not P1.is_leg(k)}
            rmin, fmax = min(right.values()), max(false.values())
            ok = fmax <= LIMIT
            print(f"|{ta} · {tr}|{rmin:.0%}|{fmax:.1%}|{'만족' if ok else '불만족'}|")
            if ok:
                key = (-rmin, fmax, -tr, -ta)
                if best is None or key < best[0]:
                    best = (key, (ta, tr))
    if best is None:
        print("\nSELECTED NONE")
        return
    ta, tr = best[1]
    print(f"\n고른 설정 ta {ta} · tr {tr}")
    print("|칸|로그|서기 판정 맞는 다리|틀린 다리|판정 없음|다리 판정|")
    print("|---|---:|---:|---|---:|---:|")
    for k, v in G.items():
        d = [pr.dec(n, ta, tr) for n in v]
        if P1.is_leg(k):
            wrong = [x for x in d if x is not None and x != k[0][3:5]]
            u, c = np.unique(wrong, return_counts=True) if wrong else ([], [])
            print(f"|{k[0]} · {k[1]}|{len(v)}|{np.mean([x == k[0][3:5] for x in d]):.0%}|{', '.join(f'{a} {b}' for a, b in zip(u, c)) or '-'}|"
                  f"{np.mean([x is None for x in d]):.0%}|–|")
        else:
            print(f"|{k[0]} · {k[1]}|{len(v)}|–|–|–|{np.mean([x is not None for x in d]):.1%}|")
    print(f"\nSELECTED {ta} {tr}")


def test(pset, dset, fpaths, lpaths, switch_path, M):
    from d112_trigger import Data, first, groups, leg_log, summary
    ta, tr = (float(x) for x in pset.split())
    T, a, m = dset.split()
    T, a, m = int(T), float(a), float(m)
    pr = Probe(fpaths)
    D = Data(lpaths, "L", M)
    print(f"서기 판정 ta {ta} · tr {tr} (기준 자세 {', '.join(sorted(pr.R))}) + 뒷받침 규칙 D T {T} · a {a} · m {m} (모델 L), 무작위 묶음 {M}개")
    print("|무리 · 조건|로그|맞는 다리|틀린 다리|판정 없음|서기 판정 몫|판정 전 낙상 없이 맞는 다리|판정 전 낙상 없음|판정 전 걷기 낙상 평균 [최대]|판정 시각 평균 [최대] (초)|")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    rows, l1, l2 = {}, True, True
    for k in sorted(D.leg):
        R = []
        for n in D.leg[k]:
            true = k[0][3:5]
            g = pr.dec(n, ta, tr)
            if g is not None:
                R.append((n, true, g, 0, 0.0, "probe", 0))
            else:
                R.append((n, true) + leg_log(D.Z, D.legst[n], n, T, a, m))
        rows[k] = R
        right, zero, nofall, fm, tm = summary(R)
        wrong = [r[2] for r in R if r[2] is not None and r[2] != r[1]]
        u, c = np.unique(wrong, return_counts=True) if wrong else ([], [])
        none = np.mean([r[2] is None for r in R])
        pshare = np.mean([r[5] == "probe" for r in R])
        print(f"|{k[0]} · {k[1]}|{len(R)}|{right:.0%}|{', '.join(f'{x} {y}' for x, y in zip(u, c)) or '-'}|{none:.0%}|{pshare:.0%}|{zero:.0%}|"
              f"{nofall:.0%}|{fm:.2f} [{max(r[3] for r in R)}]|{tm:.2f} [{max(r[4] for r in R):.2f}]|")
        l1 &= nofall >= ZERO and fm <= FALLS
        l2 &= right >= RIGHT
    print()
    print("|무리 · 조건|로그|6개 묶음 중 다리 판정|그중 서기 판정|다리 판정이 난 로그 (로그 하나만 볼 때)|")
    print("|---|---:|---:|---:|---:|")
    l3 = True
    rng = np.random.default_rng(139)  # true ALL cells (not in d112_trigger.Data): their own sets, the other cells' sets unchanged
    for k, v in sorted(groups(D.Z).items()):
        if k[0].startswith("pall"):
            D.free[k] = v
            D.sets[k] = [list(rng.choice(v, 6, replace=False)) for _ in range(M)]
            D.setst[k] = [D.S.run(L6)[:3] for L6 in D.sets[k]]
    for k in sorted(D.free):
        hits, probe_hits = 0, 0
        for L6, st in zip(D.sets[k], D.setst[k]):
            p = pr.dec(L6[0], ta, tr) is not None
            hits += p or first(st, T, a, m) is not None
            probe_hits += p
        single = sum(pr.dec(n, ta, tr) is not None or first(D.S.run([n]), T, a, m) is not None for n in D.free[k])
        share = hits / len(D.sets[k])
        l3 &= share <= LIMIT
        print(f"|{k[0]} · {k[1]}|{len(D.free[k])}|{share:.1%}|{probe_hits / len(D.sets[k]):.1%}|{single}|")
    print()
    print(f"L1 {'만족' if l1 else '불만족'} · L2 {'만족' if l2 else '불만족'} · L3 {'만족' if l3 else '불만족'}")
    with open(switch_path, "w") as f:
        for v in rows.values():
            for n, true, leg, falls, sec, s, t in v:
                if leg == true:
                    if s == "probe":
                        f.write(f"{n} {leg} 0 0\n")
                    else:
                        f.write(f"{n} {leg} {t + 1 if s == 's03' else -1} {0 if s == 's03' else t + 1}\n")


def main():
    mode = sys.argv[1]
    if mode == "ref":
        ref(sys.argv[2], sys.argv[3:])
    elif mode == "dev":
        dev(sys.argv[2])
    elif mode == "test":
        test(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]) if len(sys.argv) > 7 else 2000)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
