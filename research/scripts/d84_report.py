"""Design 84 report: seed-ensemble students (action average of the retrained students of a range) at actual cap 0.37.
Arms (RUN_ROOT eval/0.37/UNIT/NAME_COND_s0, original design-79 seeds):
  A  d84_a_k{k}: every candidate of the range (0.28, 0.35, 0.36: PPO seeds 1-8; 0.33, 0.34: seeds 1-4);
  A4 d84_a4_k{k}: seeds 1-4 (0.28, 0.35, 0.36);  AT d84_at: T, TA, TB.
Candidate test results: design 83 (0.28, 0.35, 0.36) and design 82 (0.33, 0.34).
- E2 (pass): in every session the A ensemble of the session's range satisfies the design-79 rule against P = mean(T, TA, TB).
- E1 (ensemble gain, nuisance sessions): A falls <= the range candidates' mean falls in every nuisance session, and the sum of A
  falls <= 0.6 x the sum of the candidates' mean falls.
Usage: d84_report.py RUN_ROOT D79 D80 D81 D82 D83 OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d81_report as Q  # noqa: E402

EIGHT = ("028", "035", "036")


def cands(k):
    base = [f"d81_k{k}"] + [f"d82_k{k}_p{p}" for p in (2, 3, 4)]
    return base + [f"d83_k{k}_p{p}" for p in (5, 6, 7, 8)] if k in EIGHT else base


def main():
    root, d79, d80, d81, d82, d83, out = (Path(x) for x in sys.argv[1:8])
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((d80 / "identification.json").read_text())
    sel83 = json.loads((d83 / "report" / "paired.json").read_text())["sessions"]
    T = {c: R.rows_of(d79, "0.37", "d79_t", c) for c in "n0"}
    TA = {c: R.rows_of(d81, "0.37", "d81_ta", c) for c in "n0"}
    TB = {c: R.rows_of(d81, "0.37", "d81_tb", c) for c in "n0"}
    P = {c: Q.pooled(T[c], TA[c], TB[c]) for c in "n0"}
    ens = lambda name, c: R.rows_of(root, "0.37", name, f"{c}_s0")  # noqa: E731
    cand = lambda k, x, c: R.rows_of(d83 if k in EIGHT else d82, "0.37", x, c)  # noqa: E731
    res = dict(sessions={}, a4={}, at={})
    L = ["# seed 앙상블 학생 (설계 84)", "",
         "## 주 비교 · 범위의 후보 전체 앙상블 A (실제 상한 0.37, 세션 조건, 원래 seed, 72시험)", "",
         "|세션|범위|구성원 수|A 낙상|후보 평균 낙상|후보 최선|설계 83 선택 낙상|A return − P [95%]|A 낙상 / P|E2|",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    E2, G1each, na, nmean = True, True, 0.0, 0.0
    qual = {}
    for key, s in ident.items():
        k, cond = f"{round(s['centre'] * 100):03d}", s["cond"]
        a = ens(f"d84_a_k{k}", cond)
        f = [R.falls(cand(k, x, cond)) for x in cands(k)]
        c = Q.like(a, P[cond])
        E2 &= c["ok"]
        mean_f = float(np.mean(f))
        if cond == "n":
            na += R.falls(a)
            nmean += mean_f
            G1each &= R.falls(a) <= mean_f
        res["sessions"][key] = dict(c, range=k, members=len(f), cand_falls=f, mean_falls=mean_f)
        qual[(f"d84_a_k{k}", cond)] = a
        L.append(f"|{key}|U({int(k) / 100:.2f}, {int(k) / 100 + 0.10:.2f})|{len(f)}|{R.falls(a)}|{mean_f:.1f}|{min(f)}|"
                 f"{sel83[key]['falls'][0]}|{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]|{c['falls'][0]} / {c['falls'][1]:.1f}|"
                 f"{'만족' if c['ok'] else '불만족'}|")
    E1 = bool(G1each and na <= 0.6 * nmean)
    L += ["", f"E2 · {'만족' if E2 else '불만족'}",
          f"E1 · {'만족' if E1 else '불만족'} (교란 세션 A 낙상 합 {na:g}, 후보 평균 낙상 합 {nmean:.1f}, 비 {na / max(nmean, 1e-9):.2f}; "
          f"세션마다 A ≤ 평균 {'예' if G1each else '아니오'})", "",
          "## 보조 · seed 1–4 앙상블 A4", "",
          "|범위 · 조건|A4 낙상|seed 1–4 평균 낙상|A4 return − P [95%]|P만큼|", "|---|---:|---:|---:|---|"]
    for k, cond in (("028", "n"), ("035", "n"), ("036", "n"), ("035", "0")):
        a4 = ens(f"d84_a4_k{k}", cond)
        f = [R.falls(cand(k, x, cond)) for x in cands(k)[:4]]
        c = Q.like(a4, P[cond])
        res["a4"][f"{k}_{cond}"] = dict(c, mean_falls=float(np.mean(f)))
        L.append(f"|{k} · {cond}|{R.falls(a4)}|{np.mean(f):.1f}|{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]|{'만족' if c['ok'] else '불만족'}|")
    L += ["", "## 보조 · 참 크기 학생 3개 앙상블 AT", "",
          "|조건|AT 낙상|T, TA, TB 낙상|AT return − P [95%]|P만큼|", "|---|---:|---|---:|---|"]
    for cond in "n0":
        at = ens("d84_at", cond)
        c = Q.like(at, P[cond])
        res["at"][cond] = c
        qual[("d84_at", cond)] = at
        L.append(f"|{cond}|{R.falls(at)}|{R.falls(T[cond])}, {R.falls(TA[cond])}, {R.falls(TB[cond])}|"
                 f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]|{'만족' if c['ok'] else '불만족'}|")
    L += ["", "## 동작 품질 (72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in "n0":
        L.append(R.quality(f"T 설계 79 · {c}", T[c]))
    for (p, c), x in sorted(qual.items()):
        L.append(R.quality(f"{p} · {c}", x))
    if E2:
        rule = "1 · 통과 → 새 고장 크기에서 새 식별 로그부터 앙상블 학생까지 끝까지 확인하는 설계"
    else:
        rule = "2 · E2 불만족 → 실패한 범위에서 PPO를 480 iteration으로 늘려 재학습하는 설계(seed 1–4, seed별과 앙상블 시험)"
    L[1:1] = ["", f"**종합 판정** · {'통과' if E2 else '미통과'} (E2 {'만족' if E2 else '불만족'}, E1 {'만족' if E1 else '불만족'}). "
              f"다음 단계 규칙: {rule}.", ""]
    res.update(passed=E2, E1=E1, E2=E2, rule=rule, nuisance_a=na, nuisance_mean=nmean)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
