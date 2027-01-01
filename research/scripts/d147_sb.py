"""Design 147 (registered): scoreboard 1 on the design-140 test set (gpu1; simdist image, run in a scoreboard condition root td/d147/c_NAME
= a copy of td/d140/c_NAME, with D132_VOTE=3, D130_DROP06=/run/drop06.txt, D136_ALL_ENS=1; seed base and evaluation offset of design
140: D140_SEED_BASE unset = 140000, OFF 140000).
Arms per cell (same session logs and the same 24 test episodes as design 140):
  F   frozen design-140 method: cells.json of design 140 (identification falls of the logs it walks + its routed policy's walking falls).
  E   F + rule E' (design 142, kept): early.json / cells_e.json of d141_cond_e.sh with D142_CONSEC=1 D142_J=2 on the same logs.
  ET  E + two-walker identification TW (design 144; kept only if design 146 passes): tw.json of d144_tw.py on the same R logs, W
      (d143_ka) logs walked for this design. Per session:
        TW switched (log k <= 3) and W class ALL -> TW's identification (R logs 1..k, W logs k+1..6, the six W offset logs), c_W, route
                                                   allens if c_W > 0.30 else guard;
        TW switched, W class not ALL           -> E's path, plus the walking falls of the W logs (tw.json TW - F);
        no switch                              -> E (rule E' acts only in sessions TW did not switch).
      Its routed policy is evaluated on the same 24 episodes when it differs from E's (evals_et.txt; G composed by d127_guard).
  nominal, broad, oracle: the fixed arms of design 140 (cells.json).
Modes:
  etplan NAME   after d141_cond_e.sh and d144_tw.py report: et.json (ET per cell) and evals_et.txt (evaluation lines ET needs).
  guards NAME   prints "CELL CAP" for ET guard routes whose G composite is not in eval/ yet (d127_guard input).
  cells NAME    after those evaluations: sb.json (per cell and arm: route, policy, outcome, identification falls, test falls, total,
                unit returns, quality).
  report ROOT   pools ROOT/c_NAME for NAME in D147_CONDS (default t1 t2 t3 t4 h3); arms F, E and, when D147_TW=1, ET. Scoreboard
                checks S1-S3 for the final arm (ET if D147_TW=1, else E) against F; tables per family, decision outcomes, H1/H2 as
                design 140; paired cell bootstrap (10000 draws, rng 147)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402

FAMS = (("none", "고장 없음"), ("pcap", "상한"), ("leg", "다리 K_p 0"), ("pall", "ALL K_p"))
RANK = {"right": 2, "fallback": 1, "missed": 0, "wrong": 0}
OFF = os.environ.get("D147_OFF", "") or "140000"  # design 149 stage B: 149000


def policy_of(route, frozen_route, frozen_policy):
    if route == frozen_route:
        return frozen_policy
    return {"allens": "%s_ens" % L.ALLENS[0], "guard": "d128_g_ens"}[route]


def e_arm(cell, v, e, true):
    from d140_cell import outcome
    if e["applies"]:
        return dict(src="E'", route=e["route"], policy=e["policy"], c=e["c"], ident_falls=e["ident_falls"], ident_settling=e["ident_settling"],
                    decision_s=e["decision_s"], outcome=outcome(cell, true, e["route"], {"A": {"cls": "ALL", "c": e["c"], "covered": None}}))
    return dict(src="F", route=v["route"], policy=v["policy"], c=v["c"], ident_falls=v["ident_falls"], ident_settling=v["ident_settling"],
                decision_s=v["decision_s"], outcome=v["outcome"])


def etplan(name):
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    cells = json.loads(Path("cells.json").read_text(encoding="utf-8"))["cells"]
    early = json.loads(Path("early.json").read_text())
    tw = json.loads(Path("tw.json").read_text())["rows"]
    out, jobs, ndiff = {}, [], 0
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        v, r = cells[cell], tw[cell]
        assert r["F"]["falls"] == v["ident_falls"] and r["F"]["route"] == v["route"], (cell, r["F"], v["ident_falls"], v["route"])
        ea = e_arm(cell, v, early[cell], true)
        if r["k"] and r["wcls"] == "ALL":
            t = r["TW"]
            et = dict(src="TW", route=t["route"], policy=policy_of(t["route"], ea["route"], ea["policy"]), c=t["c"], ident_falls=t["falls"],
                      ident_settling=t["settling"], decision_s=t["walk_s"], outcome=t["outcome"])
        elif r["k"]:
            dx = [r["TW"][k] - r["F"][k] for k in ("falls", "settling", "walk_s")]
            et = dict(ea, src=ea["src"] + "+W", ident_falls=ea["ident_falls"] + dx[0], ident_settling=ea["ident_settling"] + dx[1],
                      decision_s=ea["decision_s"] + dx[2])
        else:
            et = dict(ea)
        et["k"], et["wcls"] = r["k"], r["wcls"]
        cap = L.cap_of(true, kp)
        if et["policy"] != ea["policy"]:
            ndiff += 1
            if et["route"] == "allens":
                jobs += L.ev("s", f"{cell}-{et['policy']}", L.members(*L.ALLENS), letter, cap, kp, int(OFF))
            else:
                jobs += L.ev("s", f"{cell}-{L.F1[0]}_ens", L.members(*L.F1), letter, cap, kp, int(OFF)) + \
                    L.ev("s", f"{cell}-{L.LL[0]}_ens", L.members(*L.LL), letter, cap, kp, int(OFF))
        et["cap"] = "%.2f" % cap
        out[cell] = et
    Path("et.json").write_text(json.dumps(out, indent=1) + "\n")
    Path("evals_et.txt").write_text("".join(x + "\n" for x in jobs))
    print(f"ET: TW {sum(v['src'] == 'TW' for v in out.values())}, E+W {sum(v['src'].endswith('+W') for v in out.values())}, "
          f"policy differs from E {ndiff}; "
          f"evaluation lines {len(jobs)}")


def guards(name):
    et = json.loads(Path("et.json").read_text())
    for cell, v in et.items():
        if v["route"] == "guard" and not all((Path("eval") / v["cap"] / str(u) / f"{cell}-d128_g_ens_n_s{OFF}" / "planner_eval.json").is_file()
                                             for u in L.UNITS):
            print(cell, v["cap"])


def arm_rec(a, ev, rets):
    return dict(a, test_falls=ev["falls"], total=a["ident_falls"] + ev["falls"], ret=ev["ret"], unit_rets=[u["ret"] for u in ev["units"]],
                rets=rets, quality={k: ev[k] for k in ("action_change", "torque", "sway", "track")}, test_settling=ev["settling"])


def cells_(name):
    from d140_cell import evals
    from d141_cell import rets
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    cells = json.loads(Path("cells.json").read_text(encoding="utf-8"))["cells"]
    early = json.loads(Path("early.json").read_text())
    et = json.loads(Path("et.json").read_text()) if Path("et.json").is_file() else None
    res = dict(cond=name, set=cset, nuisance=nui or "none", letter=letter, cells={})
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        cap = "%.2f" % L.cap_of(true, kp)
        v = cells[cell]
        ev = lambda p: evals(f"{cell}-{p}", cap, letter, OFF)  # noqa: E731
        rt = lambda p: rets(f"{cell}-{p}", cap, letter, OFF)  # noqa: E731
        fz = dict(src="F", route=v["route"], policy=v["policy"], c=v["c"], ident_falls=v["ident_falls"], ident_settling=v["ident_settling"],
                  decision_s=v["decision_s"], outcome=v["outcome"])
        arms = {"F": arm_rec(fz, ev(v["policy"]), rt(v["policy"]))}
        assert arms["F"]["total"] == v["total_method"], cell
        ea = e_arm(cell, v, early[cell], true)
        arms["E"] = arm_rec(ea, ev(ea["policy"]), rt(ea["policy"]))
        if et is not None:
            arms["ET"] = arm_rec({k: x for k, x in et[cell].items() if k != "cap"}, ev(et[cell]["policy"]), rt(et[cell]["policy"]))
        fixed = {k: dict(falls=a["falls"], ret=a["ret"], unit_rets=[u["ret"] for u in a["units"]]) for k, a in v["arms"].items() if k != "method"}
        res["cells"][cell] = dict(true=true, kp=kp, arms=arms, fixed=fixed)
    Path("sb.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"sb.json: {name}, arms {', '.join(arms)}")


def tcrit(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.95, df))
    except ImportError:
        return 1.645 + 1.6 / max(df, 1)


def report(root):
    tw = os.environ.get("D147_TW", "") == "1"
    arms = ("F", "E", "ET") if tw else ("F", "E")
    fin = arms[-1]
    lab = {"F": "얼린 방법 (설계 140)", "E": "+ 규칙 E′", "ET": "+ 규칙 E′ + TW"}
    rows = []
    for c in os.environ.get("D147_CONDS", "t1 t2 t3 t4 h3").split():
        d = json.loads((Path(root) / f"c_{c}" / "sb.json").read_text())
        rows += [dict(cond=c, cell=k, **v) for k, v in d["cells"].items()]
    fam = lambda cell: next(k for k, _ in FAMS if cell.startswith(k))  # noqa: E731
    S = lambda rs, a, k: sum(r["arms"][a][k] for r in rs)  # noqa: E731
    print(os.environ.get("D147_TITLE", "# 설계 147 · 점수판 1 (설계 140 시험 묶음, 칸 60)") + "\n")
    print(f"팔: {', '.join(lab[a] for a in arms)}; 고정 팔(공칭, 넓은 범위, 오라클)은 설계 140 그대로. ET 포함: {'예 (설계 146 통과)' if tw else '아니오'}\n")
    print("## 총 낙상 (식별 걷기 + 시험 24회, 칸 60 합)")
    print("|팔|총 낙상|식별 걷기 낙상|시험 낙상|")
    print("|---|---:|---:|---:|")
    for a in arms:
        print(f"|{lab[a]}|{S(rows, a, 'total')}|{S(rows, a, 'ident_falls')}|{S(rows, a, 'test_falls')}|")
    for k, nm in (("nominal", "공칭 정책"), ("broad", "넓은 범위 정책"), ("oracle", "오라클")):
        print(f"|{nm}|{sum(r['fixed'][k]['falls'] for r in rows)}|–|{sum(r['fixed'][k]['falls'] for r in rows)}|")
    print("\n## 고장 무리별 총 낙상")
    print("|무리|칸|" + "|".join(lab[a] for a in arms) + "|오라클|")
    print("|---|---:|" + "---:|" * (len(arms) + 1))
    for p, nm in FAMS:
        rs = [r for r in rows if fam(r["cell"]) == p]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(S(rs, a, "total")) for a in arms) + f"|{sum(r['fixed']['oracle']['falls'] for r in rs)}|")
    print("\n## 판정 정확도 (세션 수: 맞음 / 대체 G / 놓침 / 틀림)")
    print("|팔|" + "|".join(nm for _, nm in FAMS) + "|전체|")
    print("|---|" + "---|" * (len(FAMS) + 1))
    for a in arms:
        cnt = lambda rs: "/".join(str(sum(r["arms"][a]["outcome"] == o for r in rs)) for o in ("right", "fallback", "missed", "wrong"))  # noqa: E731
        print(f"|{lab[a]}|" + "|".join(cnt([r for r in rows if fam(r["cell"]) == p]) for p, _ in FAMS) + f"|{cnt(rows)}|")
    print("\n## 판정까지 걷기 · 정지 구간 낙상 (칸 60 합)")
    print("|팔|판정까지 걷기 (초)|식별 정지 구간 낙상|")
    print("|---|---:|---:|")
    for a in arms:
        print(f"|{lab[a]}|{S(rows, a, 'decision_s'):.0f}|{S(rows, a, 'ident_settling')}|")
    print("\n## 넓은 범위 정책 대비 (설계 140 H1 · H2와 같은 계산)")
    print("|팔|H1a 총 낙상 < 공칭|H1b 총 낙상 < 넓은 범위|H2 return 차이 한쪽 95% 하한 (허용 −10%)|평균 return|")
    print("|---|---|---|---|---:|")
    nom, br = sum(r["fixed"]["nominal"]["falls"] for r in rows), sum(r["fixed"]["broad"]["falls"] for r in rows)
    bm = float(np.mean([u for r in rows for u in r["fixed"]["broad"]["unit_rets"]]))
    h2 = {}
    for a in arms:
        d = np.array([x - y for r in rows for x, y in zip(r["arms"][a]["unit_rets"], r["fixed"]["broad"]["unit_rets"])])
        lb = float(d.mean() - tcrit(len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
        h2[a] = lb >= -0.10 * bm
        print(f"|{lab[a]}|{S(rows, a, 'total') < nom} ({S(rows, a, 'total')} 대 {nom})|{S(rows, a, 'total') < br} ({S(rows, a, 'total')} 대 {br})|"
              f"{lb:+.2f} (허용 {-0.10 * bm:.2f}) {'만족' if h2[a] else '불만족'}|{np.mean([r['arms'][a]['ret'] for r in rows]):.2f}|")
    print("\n## 동작 품질 (칸 평균)")
    print("|팔|행동 변화|토크|흔들림 (rad/s)|속도 추종|")
    print("|---|---:|---:|---:|---:|")
    for a in arms:
        q = {k: np.mean([r["arms"][a]["quality"][k] for r in rows]) for k in ("action_change", "torque", "sway", "track")}
        print(f"|{lab[a]}|{q['action_change']:.3f}|{q['torque']:.3f}|{q['sway']:.3f}|{q['track']:.3f}|")
    print("\n## 얼린 방법과 경로 · 결과가 다른 세션")
    print("|조건 · 칸|" + "|".join(f"{lab[a]} 경로 · 결과 · 총 낙상" for a in arms) + "|")
    print("|---|" + "---|" * len(arms))
    for r in rows:
        if any(r["arms"][a]["route"] != r["arms"]["F"]["route"] or r["arms"][a]["outcome"] != r["arms"]["F"]["outcome"] for a in arms):
            print(f"|{r['cond']} · {r['cell']}|" + "|".join(f"{r['arms'][a]['route']} · {r['arms'][a]['outcome']} · {r['arms'][a]['total']}" for a in arms) + "|")
    d = np.array([r["arms"][fin]["total"] - r["arms"]["F"]["total"] for r in rows], float)
    rng = np.random.default_rng(147)
    bs = np.array([d[rng.integers(0, len(d), len(d))].sum() for _ in range(10000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    worse = [f"{r['cond']}·{r['cell']} ({r['arms']['F']['outcome']} -> {r['arms'][fin]['outcome']})" for r in rows
             if RANK[r["arms"][fin]["outcome"]] < RANK[r["arms"]["F"]["outcome"]]]
    s1 = d.sum() < 0 and hi < 0
    s2 = not worse
    s3 = h2[fin]
    print(f"\n최종 팔: {lab[fin]}")
    print(f"S1 {'met' if s1 else 'not met'}: 총 낙상 차이 (최종 − 얼린) 합 {d.sum():+.0f} (얼린 {S(rows, 'F', 'total')}), 칸 bootstrap 95% [{lo:+.0f}, {hi:+.0f}]")
    print(f"S2 {'met' if s2 else 'not met'}: 결과 순위가 얼린 방법보다 낮은 세션 {len(worse)}개" + (f" ({', '.join(worse)})" if worse else ""))
    print(f"S3 {'met' if s3 else 'not met'}: H2 (넓은 범위 대비 return 비열등)")
    print(f"\nSCOREBOARD S1 {'met' if s1 else 'not met'} · S2 {'met' if s2 else 'not met'} · S3 {'met' if s3 else 'not met'} (final arm {fin})")


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    {"etplan": etplan, "guards": guards, "cells": cells_, "report": report}[mode](arg)
