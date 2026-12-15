"""Design 83 report: more PPO seeds (5-8) for the ranges whose design-82 selection failed G2, selection over 8 candidates.
Ranges 0.28, 0.35, 0.36: candidates d81_k{k} (seed 1), d82_k{k}_p{2,3,4}, d83_k{k}_p{5..8}; the design-82 validation and test
outputs of seeds 1-4 are copied into RUN_ROOT. Ranges 0.33, 0.34 (sessions 02, 01): the design-82 selection and results as they
are (read from D82_ROOT). Validation: cap c, nuisance-DR centre, seed offset 2000; selection: fewest validation falls, ties broken by
the higher mean first return. Test: actual cap 0.37, the session's condition, original seeds.
- G2 (pass): in every session the selected candidate satisfies the design-79 rule against P = mean(T, TA, TB) (design 81).
- G1 (selection gain, nuisance sessions): selected falls <= the 8 candidates' mean falls in every nuisance session, and the sum of
  selected falls <= 0.6 x the sum of the candidates' mean falls.
- O (reachability): in every session whose selected candidate fails G2, at least one of its range's candidates satisfies the
  design-79 rule against P.
Usage: d83_report.py RUN_ROOT D79_ROOT D80_ROOT D81_ROOT D82_ROOT OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d81_report as Q  # noqa: E402

NEW = ("028", "035", "036")


def cands(k):
    base = [f"d81_k{k}"] + [f"d82_k{k}_p{p}" for p in (2, 3, 4)]
    return base + [f"d83_k{k}_p{p}" for p in (5, 6, 7, 8)] if k in NEW else base


def main():
    root, d79, d80, d81, d82, out = (Path(x) for x in sys.argv[1:7])
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((d80 / "identification.json").read_text())
    T = {c: R.rows_of(d79, "0.37", "d79_t", c) for c in "n0"}
    P = {c: Q.pooled(T[c], R.rows_of(d81, "0.37", "d81_ta", c), R.rows_of(d81, "0.37", "d81_tb", c)) for c in "n0"}
    mret = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
    src = lambda k: root if k in NEW else d82  # noqa: E731
    res = dict(sessions={}, validation={})
    L = ["# PPO seed 5–8 추가 + sim 검증 선택 (설계 83)", "",
         "## 검증 (식별 크기 c, DR 가운데 교란, seed offset 2000) → 선택", "",
         "|범위|후보 (PPO seed)|검증 낙상|검증 return|선택|", "|---|---|---:|---:|---|"]
    chosen = {}
    for c in sorted({f"{s['centre']:.2f}" for s in ident.values() if "centre" in s}):
        k = f"{round(float(c) * 100):03d}"
        v = {x: R.rows_of(src(k), c, x, "n_s2000") for x in cands(k)}
        score = {x: (R.falls(r), -mret(r)) for x, r in v.items()}
        pick = min(score, key=lambda x: score[x])
        chosen[k] = pick
        res["validation"][k] = {x: dict(falls=R.falls(r), ret=mret(r)) for x, r in v.items()}
        res["validation"][k]["selected"] = pick
        for i, x in enumerate(cands(k)):
            tag = "" if k in NEW else " · 설계 82 그대로"
            L.append(f"|U({c}, {float(c) + 0.10:.2f}){tag}|{x} ({i + 1})|{R.falls(v[x])}|{mret(v[x]):.2f}|{'◀' if x == pick else ''}|")
    L += ["", "## 시험 (실제 상한 0.37, 세션 조건, 원래 seed)", "",
          "|세션|후보별 낙상 (seed 1–8)|후보 평균 낙상|선택 낙상|최선 후보 낙상|P만큼 걷는 후보 수|선택 return − P [95%]|선택 낙상 / P|G2|",
          "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    G2, nsel, nmean, G1each, O = True, 0.0, 0.0, True, True
    qual = {}
    for key, s in ident.items():
        if "centre" not in s:
            G2 = O = False
            continue
        k, cond = f"{round(s['centre'] * 100):03d}", s["cond"]
        t = {x: R.rows_of(src(k), "0.37", x, cond) for x in cands(k)}
        f = {x: R.falls(r) for x, r in t.items()}
        ok_all = {x: Q.like(r, P[cond])["ok"] for x, r in t.items()}
        pick = chosen[k]
        c = Q.like(t[pick], P[cond])
        G2 &= c["ok"]
        if not c["ok"]:
            O &= any(ok_all.values())
        mean_f = float(np.mean(list(f.values())))
        if cond == "n":
            nsel += f[pick]
            nmean += mean_f
            G1each &= f[pick] <= mean_f
        res["sessions"][key] = dict(c, selected=pick, falls_all=f, mean_falls=mean_f, like_all=ok_all,
                                    ret_all={x: mret(r) for x, r in t.items()})
        qual[(pick, cond)] = t[pick]
        L.append(f"|{key}|{' '.join(str(f[x]) for x in cands(k))}|{mean_f:.1f}|{f[pick]}|{min(f.values())}|"
                 f"{sum(ok_all.values())}/{len(ok_all)}|{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]|"
                 f"{c['falls'][0]} / {c['falls'][1]:.1f}|{'만족' if c['ok'] else '불만족'}|")
    G1 = bool(G1each and nsel <= 0.6 * nmean)
    L += ["", f"G2 · {'만족' if G2 else '불만족'}",
          f"G1 · {'만족' if G1 else '불만족'} (교란 세션 선택 낙상 합 {nsel:g}, 후보 평균 낙상 합 {nmean:.1f}, 비 {nsel / max(nmean, 1e-9):.2f}; "
          f"세션마다 선택 ≤ 평균 {'예' if G1each else '아니오'})",
          f"O · {'만족' if O else '불만족'} (G2에 실패한 세션마다 P만큼 걷는 후보가 있는가)", "",
          "## 동작 품질 (선택 학생, 72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in "n0":
        L.append(R.quality(f"T 설계 79 · {c}", T[c]))
    for (p, c), x in sorted(qual.items()):
        L.append(R.quality(f"{p} · {c}", x))
    if G2:
        rule = "1 · 통과 → 새 고장 크기에서 새 식별 로그부터 끝까지 확인하는 설계"
    elif O:
        rule = "2 · G2 불만족, O 만족 → 같은 후보를 교란 무작위화 범위의 여러 꼭짓점에서 검증해 고르는 설계(새 재학습 없음)"
    else:
        rule = "3 · G2 불만족, O 불만족 → 범위의 후보 여러 개의 행동을 평균하는 seed 앙상블 학생 설계(새 재학습 없음)"
    L[1:1] = ["", f"**종합 판정** · {'통과' if G2 else '미통과'} (G2 {'만족' if G2 else '불만족'}, G1 {'만족' if G1 else '불만족'}, "
              f"O {'만족' if O else '불만족'}). 다음 단계 규칙: {rule}.", ""]
    res.update(passed=G2, G1=G1, G2=G2, O=O, rule=rule, nuisance_selected=nsel, nuisance_mean=nmean)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
