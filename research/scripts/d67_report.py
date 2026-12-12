"""Design 67 report: nuisance-DR retraining (cap) and nuisance-DR kappa records (leg), judged under the design-66 nuisances
(A), without nuisances (B, no loss) and on the guard (G: false alarms, fault-free detection), with the registered next-step
rule (first matching rule in order). Inputs are copies of the run roots holding eval/LOG/ARM/planner_eval.json."""
import argparse
import json
from pathlib import Path

import d49_report
import d53_report

CAP_LOGS, LEG_LOGS = (24, 25, 26, 27, 28, 29), (36, 37, 38, 39, 40, 41)
NAMES = {"d67_irg_n": "IRG-NDR (교란)", "d67_irg_0": "IRG-NDR (교란 없음)", "d67_drn_n": "DR-NDR 학생 (교란)",
         "d67_drn_0": "DR-NDR 학생 (교란 없음)", "d66_ft": "FT (교란)", "d66_fallback": "consensus fallback (교란)",
         "d66_dr": "DR 학생 (교란)", "d66_irg": "기존 IRG (교란, 설계 66)", "ft": "FT", "fallback": "consensus fallback",
         "dr_student": "DR 학생", "nominal_student": "정상 재학습 학생", "nominal_mppi": "정상 재학습 MPPI",
         "irg7": "기존 IRG (설계 52)", "d65_irg": "기존 IRG (설계 65)"}
COMP = {("cap", "n"): ("d66_ft", "d66_fallback", "d66_dr", "d67_drn_n"),
        ("leg", "n"): ("d66_ft", "d66_fallback", "d66_dr"),
        ("cap", "0"): ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi", "d67_drn_0"),
        ("leg", "0"): ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi")}
OLD = {"cap": ("irg7", "irg7_repaired", 60), "leg": ("d65_irg", "d65_irg_repaired", 66)}


def guard(raw, arm, logs):
    out = []
    for log in logs:
        g = json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"]
        out.append(g)
    return out


def alarms(gs):
    return sum(sum(t for d, t in zip(g["decision"], g["tripped"]) if d) for g in gs)


def on_fallback(gs):
    return sum(sum((not d) or t for d, t in zip(g["decision"], g["tripped"])) for g in gs)


def sources(raw, arm, logs):
    tot = {"학생만": [0, 0], "회복 경보": [0, 0], "시작 fallback": [0, 0]}
    for log in logs:
        d = json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())
        g = d["protocol"]["guard"]
        for i, r in enumerate(d["rows"]):
            k = "시작 fallback" if not g["decision"][i] else ("회복 경보" if g["tripped"][i] else "학생만")
            tot[k][0] += 1
            tot[k][1] += r["active_falls"]
    return tot


def kappa(gs):
    return [round(float(g["repair_calibration"]["kappa"]), 3) for g in gs]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cap", type=Path, required=True, help="design-49 root copy")
    p.add_argument("--leg", type=Path, required=True, help="design-62 root copy")
    p.add_argument("--leg54", type=Path, required=True, help="design-54 root copy (leg FT, fallback, nominal student, nominal MPPI)")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d49_report.NAMES.update(NAMES)
    res, L = {}, ["# Go1 교란 무작위화 재학습 (설계 67)", ""]
    for f, logs in (("cap", CAP_LOGS), ("leg", LEG_LOGS)):
        d53_report.LOGS = logs
        raw = a.cap if f == "cap" else a.leg
        title = "토크 상한 30%" if f == "cap" else "FL K_p = 0"
        res[f] = {}
        for cond in ("n", "0"):
            irg = f"d67_irg_{cond}"
            rows = d53_report.rows_of(raw, irg)
            for c in COMP[(f, cond)]:
                src = a.leg54 if (f == "leg" and cond == "0" and c != "dr_student") else raw
                rows += d53_report.rows_of(src, c)
            falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in {r["arm"] for r in rows}}
            cmp = {}
            for c in COMP[(f, cond)]:
                r = d53_report.paired(irg, c, rows, "first_controlled_return")
                r["falls"] = (falls[irg], falls[c])
                r["passed"] = bool(r["lo"] > 0 and falls[irg] <= falls[c])
                cmp[c] = r
            ok = all(r["passed"] for r in cmp.values())
            res[f][cond] = dict(comparisons=cmp, passed=ok, falls=falls)
            part = "A · 교란 있음" if cond == "n" else "B · 교란 없음"
            L += [f"## {part} · {title}", "", f"**판정** · {'통과' if ok else '미통과'}", "",
                  "IRG-NDR − 비교군, 로그별 첫 자력 보행 return 차이, 95% paired t 구간, 낙상(72시험) IRG / 비교군.", "",
                  "|비교군|" + "|".join(f"로그 {l}" for l in logs) + "|평균|95% 구간|낙상|통과|", "|---|" + "---:|" * 9 + "---|"]
            for c, r in cmp.items():
                L.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                         f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
            L += ["", "### 동작 품질 (72시험)", "", d49_report.HEAD, d49_report.SEP] + \
                 [d49_report.arm_row(k, rows) for k in (irg,) + COMP[(f, cond)]] + [""]
        old, old_rep, old_det = OLD[f]
        g_n, g_0 = guard(raw, "d67_irg_n", logs), guard(raw, "d67_irg_0", logs)
        g_rep, g_old = guard(raw, "d67_irg_repaired_0", logs), guard(raw, old, logs)
        det, need = on_fallback(g_rep), old_det - 6
        res[f]["guard"] = dict(alarms_n=alarms(g_n), alarms_0=alarms(g_0), detect=det, need=need,
                               kappa_new=kappa(g_0), kappa_old=kappa(g_old),
                               ok=bool(alarms(g_n) <= 3 and alarms(g_0) <= 3 and det >= need))
        gd = res[f]["guard"]
        L += [f"## G · guard · {title}", "", f"**판정** · {'통과' if gd['ok'] else '미통과'}", "",
              "|항목|값|기준|", "|---|---:|---|",
              f"|오경보, 교란 있음 (실제 고장 72시험)|{gd['alarms_n']}|≤ 3|",
              f"|오경보, 교란 없음 (실제 고장 72시험)|{gd['alarms_0']}|≤ 3|",
              f"|고장 없음에서 fallback으로 (72시험)|{det}|≥ {need} (기존 {old_det})|", "",
              f"κ 로그별 · 새 {gd['kappa_new']} · 기존 {gd['kappa_old']}", ""]
        src_new = sources(raw, "d67_irg_n", logs)
        src_old = sources(raw, "d66_irg", logs)
        res[f]["sources"] = dict(new=src_new, old=src_old)
        L += ["### 낙상 출처 · 교란 있음 (진단, 시험 수 / 낙상)", "", "|출처|IRG-NDR|기존 IRG (설계 66)|", "|---|---:|---:|"] + \
             [f"|{k}|{src_new[k][0]} / {src_new[k][1]}|{src_old[k][0]} / {src_old[k][1]}|" for k in src_new] + [""]
        d53_report.LOGS = logs
        rows = d53_report.rows_of(raw, "d67_irg_0") + d53_report.rows_of(raw, old)
        eff = d53_report.paired("d67_irg_0", old, rows, "first_controlled_return")
        rows_n = d53_report.rows_of(raw, "d67_irg_n") + d53_report.rows_of(raw, "d66_irg")
        eff_n = d53_report.paired("d67_irg_n", "d66_irg", rows_n, "first_controlled_return")
        res[f]["vs_old"] = dict(none=eff, nuisance=eff_n)
        L += [f"진단 · IRG-NDR − 기존 IRG: 교란 없음 {eff['mean']:+.2f} [{eff['lo']:+.2f}, {eff['hi']:+.2f}], "
              f"교란 있음 {eff_n['mean']:+.2f} [{eff_n['lo']:+.2f}, {eff_n['hi']:+.2f}].", ""]
    A = res["cap"]["n"]["passed"] and res["leg"]["n"]["passed"]
    B = res["cap"]["0"]["passed"] and res["leg"]["0"]["passed"]
    G = res["cap"]["guard"]["ok"] and res["leg"]["guard"]["ok"]
    student_only = res["cap"]["sources"]["new"]["학생만"]
    student_only_0 = sources(a.cap, "d67_irg_0", CAP_LOGS)["학생만"]
    rule = None
    if not G:
        rule = "1 · G 미통과 → 두 가설 방식 회복 감지 설계"
    elif not res["cap"]["n"]["passed"]:
        only_drn = [c for c, r in res["cap"]["n"]["comparisons"].items() if not r["passed"]] == ["d67_drn_n"]
        if student_only[1] > 2 * student_only_0[1]:
            rule = f"2 · A 토크 미통과, 학생만 낙상 교란 {student_only[1]} > 2 × 교란 없음 {student_only_0[1]} → 긴 관측 이력 설계"
        elif only_drn:
            rule = "3 · A 토크가 DR-NDR에게만 짐 → 식별 범위와 넓은 범위를 섞는 재학습"
        else:
            rule = "규칙 2·3 밖의 A 토크 미통과 (등록된 규칙 없음, 사용자 보고)"
    elif not B:
        rule = "4 · B 미통과 → 교란 무작위화 범위 조정"
    elif not res["leg"]["n"]["passed"]:
        rule = "5 · A 다리만 미통과"
    else:
        rule = "6 · 종합 통과 → 식별 문제(설계 66 A)"
    passed = bool(A and B and G)
    L[1:1] = ["", f"**종합 판정** · {'통과' if passed else '미통과'} (A {'통과' if A else '미통과'}, B {'통과' if B else '미통과'}, "
              f"G {'통과' if G else '미통과'}). 다음 단계 규칙: {rule}.", ""]
    res.update(passed=passed, A=A, B=B, G=G, rule=rule, cap_student_only=dict(nuisance=student_only, none=student_only_0))
    (a.out / "paired.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
