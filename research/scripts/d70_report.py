"""Design 70 report: cap fault with the joint-residual CUSUM guard (arms d70_*); the leg fault is design 69 unchanged (arms
d69_*, method not changed). Same judging as design 69: design 67 (A under
the design-66 nuisances, B without, G guard) plus the registered secondary quantities (fault-free detection under the
nuisances, detection delay, calibration separation) and the registered next-step rule. Inputs: copies of the run roots."""
import argparse
import json
from pathlib import Path

import d49_report
import d53_report

CAP_LOGS, LEG_LOGS = (24, 25, 26, 27, 28, 29), (36, 37, 38, 39, 40, 41)
PRE = {"cap": "d70", "leg": "d69"}
OLDARM = {"cap": "d69", "leg": "d68"}
NAMES = {"d70_irg_n": "IRG-관절 (교란)", "d70_irg_0": "IRG-관절 (교란 없음)", "d69_irg_n": "IRG-clip (교란)", "d69_irg_0": "IRG-clip (교란 없음)", "d67_irg_n": "IRG-NDR 창 합 (교란, 설계 67)", "d67_irg_0": "IRG-NDR 창 합 (교란 없음, 설계 67)", "d67_drn_n": "DR-NDR 학생 (교란)",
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
    res, L = {}, ["# Go1 관절 잔차 회복 감지 (설계 70)", ""]
    for f, logs in (("cap", CAP_LOGS), ("leg", LEG_LOGS)):
        d53_report.LOGS = logs
        raw = a.cap if f == "cap" else a.leg
        title = "토크 상한 30%" if f == "cap" else "FL K_p = 0"
        res[f] = {}
        for cond in ("n", "0"):
            irg = f"{PRE[f]}_irg_{cond}"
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
                  ("IRG-관절" if f == "cap" else "IRG-clip (설계 69)") + " − 비교군, 로그별 첫 자력 보행 return 차이, 95% paired t 구간, 낙상(72시험) IRG / 비교군.", "",
                  "|비교군|" + "|".join(f"로그 {l}" for l in logs) + "|평균|95% 구간|낙상|통과|", "|---|" + "---:|" * 9 + "---|"]
            for c, r in cmp.items():
                L.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                         f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
            L += ["", "### 동작 품질 (72시험)", "", d49_report.HEAD, d49_report.SEP] + \
                 [d49_report.arm_row(k, rows) for k in (irg,) + COMP[(f, cond)]] + [""]
        old, old_rep, old_det = OLD[f]
        g_n, g_0 = guard(raw, f"{PRE[f]}_irg_n", logs), guard(raw, f"{PRE[f]}_irg_0", logs)
        g_rep, g_old = guard(raw, f"{PRE[f]}_irg_repaired_0", logs), guard(raw, old, logs)
        g_rep_n = guard(raw, f"{PRE[f]}_irg_repaired_n", logs)
        det, need = on_fallback(g_rep), old_det - 6
        cal = [g["repair_calibration"] for g in g_0]
        delay = [[t for t in g["trip_tick"] if t >= 0] for g in g_rep]
        res[f]["guard"] = dict(alarms_n=alarms(g_n), alarms_0=alarms(g_0), detect=det, need=need,
                               detect_n=on_fallback(g_rep_n), kappa_new=kappa(g_0), kappa_old=kappa(g_old),
                               per_log=dict(alarms_n=[alarms([g]) for g in g_n], detect=[on_fallback([g]) for g in g_rep],
                                            detect_n=[on_fallback([g]) for g in g_rep_n]),
                               calibration=[{k: c.get(k) for k in ("r_fault", "r_free", "info_fault", "info_free", "mu_fault", "mu_free", "drift", "h", "separated",
                                                                     "free_first_crossing", "sd_fault", "sd_free", "predicted_delay",
                                                                     "fault_blocks_above_drift", "free_blocks_below_drift")} for c in cal],
                               delay_median_ticks=[float(sorted(d)[len(d) // 2]) if d else None for d in delay],
                               ok=bool(alarms(g_n) <= 3 and alarms(g_0) <= 3 and det >= need))
        gd = res[f]["guard"]
        L += [f"## G · guard · {title}", "", f"**판정** · {'통과' if gd['ok'] else '미통과'}", "",
              "|항목|값|기준|", "|---|---:|---|",
              f"|오경보, 교란 있음 (실제 고장 72시험)|{gd['alarms_n']}|≤ 3|",
              f"|오경보, 교란 없음 (실제 고장 72시험)|{gd['alarms_0']}|≤ 3|",
              f"|고장 없음에서 fallback으로 (72시험)|{det}|≥ {need} (기존 {old_det})|",
              f"|보조 · 고장 없음 + 교란에서 fallback으로 (72시험)|{gd['detect_n']}|판정 밖|", "",
              "로그별 · 교란 오경보 " + str(gd["per_log"]["alarms_n"]) + " · 고장 없음 감지 " + str(gd["per_log"]["detect"]) +
              " · 고장 없음 + 교란 감지 " + str(gd["per_log"]["detect_n"]), "",
              "보정 (로그별): " + "; ".join((f"고장처럼 보이는 비율 고장 {c['r_fault']:.3f} 정상 {c['r_free']:.3f}" if c.get("r_fault") is not None else f"μ고장 {c['mu_fault']:+.4f} μ정상 {c['mu_free']:+.4f}") + f" h {c['h']}" for c in gd["calibration"]), "",
              f"감지 지연 중앙값 (스텝, 로그별): {gd['delay_median_ticks']}", ""]
        src_new = sources(raw, f"{PRE[f]}_irg_n", logs)
        src_old = sources(raw, f"{OLDARM[f]}_irg_n", logs)
        res[f]["sources"] = dict(new=src_new, old=src_old)
        L += ["### 낙상 출처 · 교란 있음 (진단, 시험 수 / 낙상)", "", ("|출처|IRG-관절|IRG-clip (설계 69)|" if f == "cap" else "|출처|IRG-clip (설계 69)|IRG-CUSUM (설계 68)|"), "|---|---:|---:|"] + \
             [f"|{k}|{src_new[k][0]} / {src_new[k][1]}|{src_old[k][0]} / {src_old[k][1]}|" for k in src_new] + [""]
        d53_report.LOGS = logs
        new0, old0, newn, oldn = f"{PRE[f]}_irg_0", f"{OLDARM[f]}_irg_0", f"{PRE[f]}_irg_n", f"{OLDARM[f]}_irg_n"
        rows = d53_report.rows_of(raw, new0) + d53_report.rows_of(raw, old0)
        eff = d53_report.paired(new0, old0, rows, "first_controlled_return")
        rows_n = d53_report.rows_of(raw, newn) + d53_report.rows_of(raw, oldn)
        eff_n = d53_report.paired(newn, oldn, rows_n, "first_controlled_return")
        res[f]["vs_old"] = dict(none=eff, nuisance=eff_n)
        L += [("진단 · IRG-관절 − 설계 69 IRG-clip:" if f == "cap" else "진단 (설계 69와 같음) · IRG-clip − 설계 68 IRG-CUSUM:") + f" 교란 없음 {eff['mean']:+.2f} [{eff['lo']:+.2f}, {eff['hi']:+.2f}], "
              f"교란 있음 {eff_n['mean']:+.2f} [{eff_n['lo']:+.2f}, {eff_n['hi']:+.2f}].", ""]
    A = res["cap"]["n"]["passed"] and res["leg"]["n"]["passed"]
    B = res["cap"]["0"]["passed"] and res["leg"]["0"]["passed"]
    G = res["cap"]["guard"]["ok"] and res["leg"]["guard"]["ok"]
    if A and B and G:
        rule = "1 · 종합 통과 → 식별 문제(설계 66 A) 설계를 사용자에게 제안"
    elif not G:
        rule = "2 · G 미통과 → 능동 탐색(swing 토크 탐색) 회복 감지를 사용자에게 제안, 승인 뒤 등록"
    else:
        rule = "3 · G 통과, A/B 미통과 → 설계 68 규칙 4"
    passed = bool(A and B and G)
    L[1:1] = ["", f"**종합 판정** · {'통과' if passed else '미통과'} (A {'통과' if A else '미통과'}, B {'통과' if B else '미통과'}, "
              f"G {'통과' if G else '미통과'}). 다음 단계 규칙: {rule}.", ""]
    res.update(passed=passed, A=A, B=B, G=G, rule=rule)
    (a.out / "paired.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
