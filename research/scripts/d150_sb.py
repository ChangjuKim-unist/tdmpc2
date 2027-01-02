"""Design 150 (registered): scoreboard 2 = method v3 (frozen design-140 method + rule E' + the gated in-log switch G of design 149) on
the design-140 test set (the same 60 cells, session logs and 24 test episodes as designs 140 and 147).
Inputs per condition root ROOT/c_NAME (td/d150/c_NAME = hard-link copy of td/d147/c_NAME, after d149_stage_a.sh ran there):
  sb.json  design 147: arms F (frozen), E (F + rule E'), ET (record only) and the fixed arms nominal, broad, oracle of design 140;
  gs.json  design-149 code on these roots: arms E, ET, G (G = E where G does not switch).
Arms reported: F, E, G (v3). Scoreboard checks (same form as design 147, final arm G against F):
  S1 total falls over the 60 cells G < F and the paired cell bootstrap (10000 draws, rng 150) 95% upper end < 0;
  S2 no cell whose outcome rank under G is below F's (right 2 > fallback 1 > missed = wrong 0);
  S3 G meets H2 of design 140 (one-sided 95% lower bound of the unit-return difference to the broad policy >= -10% of the broad mean).
Also (descriptive, not a check): G - E paired bootstrap, tables per family, decision outcomes, H1a/H1b, quality, changed sessions.
Consistency check first: gs.json E equals sb.json E in every cell (route, outcome, identification and test falls).
Usage: python d150_sb.py report ROOT   (D150_CONDS, default t1 t2 t3 t4 h3)"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

FAMS = (("none", "고장 없음"), ("pcap", "상한"), ("leg", "다리 K_p 0"), ("pall", "ALL K_p"))
RANK = {"right": 2, "fallback": 1, "missed": 0, "wrong": 0}
ARMS = ("F", "E", "G")
LAB = {"F": "얼린 방법 (설계 140)", "E": "+ 규칙 E′ (v1)", "G": "+ 규칙 E′ + G (v3)"}


def tcrit(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.95, df))
    except ImportError:
        return 1.645 + 1.6 / max(df, 1)


def rows_of(root, conds):
    rows = []
    for c in conds:
        sb = json.loads((Path(root) / f"c_{c}" / "sb.json").read_text())
        gs = json.loads((Path(root) / f"c_{c}" / "gs.json").read_text())
        for k, v in sb["cells"].items():
            g = gs["cells"][k]["arms"]
            for key in ("route", "outcome", "ident_falls", "test_falls", "total"):
                assert g["E"][key] == v["arms"]["E"][key], (c, k, key, g["E"][key], v["arms"]["E"][key])
            rows.append(dict(cond=c, cell=k, true=v["true"], kp=v["kp"], fixed=v["fixed"],
                             arms={"F": v["arms"]["F"], "E": v["arms"]["E"], "G": g["G"]}))
    return rows


def boot(d, seed):
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].sum() for _ in range(10000)])
    return np.percentile(bs, [2.5, 97.5])


def report(root):
    conds = os.environ.get("D150_CONDS", "t1 t2 t3 t4 h3").split()
    rows = rows_of(root, conds)
    fam = lambda cell: next(k for k, _ in FAMS if cell.startswith(k))  # noqa: E731
    S = lambda rs, a, k: sum(r["arms"][a][k] for r in rs)  # noqa: E731
    print(f"# 설계 150 · 점수판 2 (v3, 설계 140 시험 묶음, 칸 {len(rows)})\n")
    print(f"팔: {', '.join(LAB[a] for a in ARMS)}; 고정 팔(공칭, 넓은 범위, 오라클)은 설계 140 그대로. "
          "E 값은 설계 147 sb.json과 설계 149 코드의 gs.json이 모든 칸에서 같음(확인함).\n")
    print("## 총 낙상 (식별 걷기 + 시험 24회, 칸 합)")
    print("|팔|총 낙상|식별 걷기 낙상|시험 낙상|")
    print("|---|---:|---:|---:|")
    for a in ARMS:
        print(f"|{LAB[a]}|{S(rows, a, 'total')}|{S(rows, a, 'ident_falls')}|{S(rows, a, 'test_falls')}|")
    for k, nm in (("nominal", "공칭 정책"), ("broad", "넓은 범위 정책"), ("oracle", "오라클")):
        print(f"|{nm}|{sum(r['fixed'][k]['falls'] for r in rows)}|–|{sum(r['fixed'][k]['falls'] for r in rows)}|")
    print("\n## 고장 무리별 총 낙상")
    print("|무리|칸|" + "|".join(LAB[a] for a in ARMS) + "|오라클|")
    print("|---|---:|" + "---:|" * (len(ARMS) + 1))
    for p, nm in FAMS:
        rs = [r for r in rows if fam(r["cell"]) == p]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(S(rs, a, "total")) for a in ARMS) + f"|{sum(r['fixed']['oracle']['falls'] for r in rs)}|")
    print("\n## 판정 정확도 (세션 수: 맞음 / 대체 G / 놓침 / 틀림)")
    print("|팔|" + "|".join(nm for _, nm in FAMS) + "|전체|")
    print("|---|" + "---|" * (len(FAMS) + 1))
    for a in ARMS:
        cnt = lambda rs: "/".join(str(sum(r["arms"][a]["outcome"] == o for r in rs)) for o in ("right", "fallback", "missed", "wrong"))  # noqa: E731
        print(f"|{LAB[a]}|" + "|".join(cnt([r for r in rows if fam(r["cell"]) == p]) for p, _ in FAMS) + f"|{cnt(rows)}|")
    print("\n## 판정까지 걷기 · 정지 구간 낙상 (칸 합)")
    print("|팔|판정까지 걷기 (초)|식별 정지 구간 낙상|")
    print("|---|---:|---:|")
    for a in ARMS:
        print(f"|{LAB[a]}|{S(rows, a, 'decision_s'):.0f}|{S(rows, a, 'ident_settling')}|")
    print("\n## 넓은 범위 정책 대비 (설계 140 H1 · H2와 같은 계산)")
    print("|팔|H1a 총 낙상 < 공칭|H1b 총 낙상 < 넓은 범위|H2 return 차이 한쪽 95% 하한 (허용 −10%)|평균 return|")
    print("|---|---|---|---|---:|")
    nom, br = sum(r["fixed"]["nominal"]["falls"] for r in rows), sum(r["fixed"]["broad"]["falls"] for r in rows)
    bm = float(np.mean([u for r in rows for u in r["fixed"]["broad"]["unit_rets"]]))
    h2 = {}
    for a in ARMS:
        d = np.array([x - y for r in rows for x, y in zip(r["arms"][a]["unit_rets"], r["fixed"]["broad"]["unit_rets"])])
        lb = float(d.mean() - tcrit(len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
        h2[a] = lb >= -0.10 * bm
        print(f"|{LAB[a]}|{S(rows, a, 'total') < nom} ({S(rows, a, 'total')} 대 {nom})|{S(rows, a, 'total') < br} ({S(rows, a, 'total')} 대 {br})|"
              f"{lb:+.2f} (허용 {-0.10 * bm:.2f}) {'만족' if h2[a] else '불만족'}|{np.mean([r['arms'][a]['ret'] for r in rows]):.2f}|")
    print("\n## 동작 품질 (칸 평균)")
    print("|팔|행동 변화|토크|흔들림 (rad/s)|속도 추종|")
    print("|---|---:|---:|---:|---:|")
    for a in ARMS:
        q = {k: np.mean([r["arms"][a]["quality"][k] for r in rows]) for k in ("action_change", "torque", "sway", "track")}
        print(f"|{LAB[a]}|{q['action_change']:.3f}|{q['torque']:.3f}|{q['sway']:.3f}|{q['track']:.3f}|")
    print("\n## G가 E와 다른 세션 (경로 · 결과 · 식별 낙상 · 시험 낙상)")
    print("|조건 · 칸|" + "|".join(LAB[a] for a in ARMS) + "|")
    print("|---|" + "---|" * len(ARMS))
    for r in rows:
        if any(r["arms"]["G"][k] != r["arms"]["E"][k] for k in ("route", "outcome", "ident_falls", "test_falls")):
            print(f"|{r['cond']} · {r['cell']}|" + "|".join(
                f"{r['arms'][a]['route']} · {r['arms'][a]['outcome']} · {r['arms'][a]['ident_falls']} · {r['arms'][a]['test_falls']}" for a in ARMS) + "|")
    d = np.array([r["arms"]["G"]["total"] - r["arms"]["F"]["total"] for r in rows], float)
    lo, hi = boot(d, 150)
    de = np.array([r["arms"]["G"]["total"] - r["arms"]["E"]["total"] for r in rows], float)
    elo, ehi = boot(de, 150)
    worse = [f"{r['cond']}·{r['cell']} ({r['arms']['F']['outcome']} -> {r['arms']['G']['outcome']})" for r in rows
             if RANK[r["arms"]["G"]["outcome"]] < RANK[r["arms"]["F"]["outcome"]]]
    s1 = d.sum() < 0 and hi < 0
    s2 = not worse
    s3 = h2["G"]
    print(f"\n(기준 아님) G − E 총 낙상 차이 합 {de.sum():+.0f}, 칸 bootstrap 95% [{elo:+.0f}, {ehi:+.0f}]")
    print(f"\nS1 {'met' if s1 else 'not met'}: 총 낙상 차이 (G − F) 합 {d.sum():+.0f} (F {S(rows, 'F', 'total')}), 칸 bootstrap 95% [{lo:+.0f}, {hi:+.0f}]")
    print(f"S2 {'met' if s2 else 'not met'}: 결과 순위가 F보다 낮은 세션 {len(worse)}개" + (f" ({', '.join(worse)})" if worse else ""))
    print(f"S3 {'met' if s3 else 'not met'}: H2 (넓은 범위 대비 return 비열등)")
    print(f"\nSCOREBOARD S1 {'met' if s1 else 'not met'} · S2 {'met' if s2 else 'not met'} · S3 {'met' if s3 else 'not met'} (final arm G = v3)")


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    {"report": report}[mode](arg)
