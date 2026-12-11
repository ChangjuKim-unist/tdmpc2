"""Design 65 report: IRG-v7c with kappa from the start-varied six-seed own records (arm d65_irg) vs the five comparators on
the uniform gain loss (design-64 run, logs 42-47) and the FL leg fault (design-62 run, logs 36-41; FT, fallback, nominal
student and nominal MPPI from design 54), with the guard criteria (false alarms under the true fault, switches without fault)."""
import argparse
import json
from pathlib import Path

import numpy as np

import d49_report
import d53_report

COMPARATORS = ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi")
NAMES = {"d65_irg": "IRG-v7c (새 κ)", "old_irg": "IRG-v7c (기존 κ)", "dr_student": "DR 학생", "ft": "FT",
         "fallback": "consensus fallback", "nominal_student": "정상 재학습 학생", "nominal_mppi": "정상 재학습 MPPI",
         "d65_irg_repaired": "IRG-v7c (새 κ)", "old_irg_repaired": "IRG-v7c (기존 κ)"}
FAULTS = {"uniform": dict(title="모든 관절 K_p × 0.35 (설계 64 로그)", logs=(42, 43, 44, 45, 46, 47), old="irg7"),
          "leg": dict(title="FL 다리 K_p = 0 (설계 62 로그)", logs=(36, 37, 38, 39, 40, 41), old="irg7c")}


def renamed(rows, arm):
    for r in rows:
        r["arm"] = arm
    return rows


def guard(raw, log, arm):
    return json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"]


def on_fallback(g):
    """Per trial: the robot ends on the fallback (start decision fallback, or recovery detection fired)."""
    if "tripped" not in g:
        return [True] * 12
    return [(not d) or t for d, t in zip(g["decision"], g["tripped"])]


def fault(name, raw, ref, out_rows):
    f = FAULTS[name]
    logs, old = f["logs"], f["old"]
    d53_report.LOGS = logs
    rows = [r for arm in ("d65_irg", "d65_irg_repaired") for r in d53_report.rows_of(raw, arm)]
    rows += renamed(d53_report.rows_of(raw, old), "old_irg") + renamed(d53_report.rows_of(raw, old + "_repaired"), "old_irg_repaired")
    rows += d53_report.rows_of(raw, "dr_student")
    rows += [r for c in COMPARATORS[1:] for r in d53_report.rows_of(ref, c)]
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in {r["arm"] for r in rows}}
    cmp = {}
    for c in COMPARATORS:
        r = d53_report.paired("d65_irg", c, rows, "first_controlled_return")
        r["falls"] = (falls["d65_irg"], falls[c])
        r["passed"] = bool(r["lo"] > 0 and falls["d65_irg"] <= falls[c])
        cmp[c] = r
    change = d53_report.paired("d65_irg", "old_irg", rows, "first_controlled_return")
    g = {arm: {log: guard(raw, log, arm) for log in logs} for arm in ("d65_irg", "d65_irg_repaired", old, old + "_repaired")}
    alarms = {arm: sum(sum(t for d, t in zip(x["decision"], x["tripped"]) if d) for x in g[arm].values() if "tripped" in x)
              for arm in ("d65_irg", old)}
    switched = {arm: sum(sum(on_fallback(x)) for x in g[arm].values()) for arm in ("d65_irg_repaired", old + "_repaired")}
    kappa = {arm: [x["repair_calibration"]["kappa"] for x in g[arm].values() if "repair_calibration" in x] for arm in ("d65_irg", old)}
    sources = {"학생으로 끝까지": [0, 0], "시작 결정이 fallback": [0, 0], "회복 감지로 넘어감 (오경보)": [0, 0]}
    for log in logs:
        x = g["d65_irg"][log]
        trial = [r for r in rows if r["arm"] == "d65_irg" and r["log"] == log]
        for i, r in enumerate(trial):
            if "tripped" not in x or not x["decision"][i]:
                k = "시작 결정이 fallback"
            elif x["tripped"][i]:
                k = "회복 감지로 넘어감 (오경보)"
            else:
                k = "학생으로 끝까지"
            sources[k][0] += 1
            sources[k][1] += r["active_falls"]
    criteria = dict(alarms_ok=alarms["d65_irg"] <= 3, detect_ok=switched["d65_irg_repaired"] >= 66)
    passed = all(r["passed"] for r in cmp.values())
    out_rows += rows
    L = [f"## {f['title']}", "", f"**주 판정** · {'통과' if passed else '미통과'}. "
         f"**오경보** {alarms['d65_irg']}/72 (기존 κ {alarms[old]}/72, 기준 ≤ 3: {'만족' if criteria['alarms_ok'] else '불만족'}). "
         f"**고장 없음에서 fallback으로** {switched['d65_irg_repaired']}/72 (기존 κ {switched[old + '_repaired']}/72, 기준 ≥ 66: "
         f"{'만족' if criteria['detect_ok'] else '불만족'}).", "",
         f"κ 평균: 새 {np.mean(kappa['d65_irg']):.4f}, 기존 {np.mean(kappa[old]):.4f} (로그별 새 κ: "
         + ", ".join(f"{k:.3f}" for k in kappa["d65_irg"]) + ").", "",
         "### IRG-v7c (새 κ) − 비교군, 로그별 첫 자력 보행 return 차이", "",
         "|비교군|" + "|".join(f"로그 {l}" for l in logs) + "|평균|95% 구간|낙상 IRG / 비교군|통과|", "|---|" + "---:|" * 9 + "---|"]
    for c in COMPARATORS:
        r = cmp[c]
        L.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                 f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
    L += ["", f"새 κ − 기존 κ (같은 시험, 판정 안 함): {change['mean']:+.2f} [{change['lo']:+.2f}, {change['hi']:+.2f}], "
          f"낙상 {falls['d65_irg']} / {falls['old_irg']}.", "", "### IRG-v7c (새 κ) 낙상 출처", "", "|출처|시험 수|낙상|", "|---|---:|---:|"]
    L += [f"|{k}|{v[0]}|{v[1]}|" for k, v in sources.items()]
    L += ["", "### 동작 품질 · 실제 고장 (72시험)", ""] + [d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("d65_irg", "old_irg") + COMPARATORS]
    L += ["", "### 진단 · 고장 없음", ""] + [d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("d65_irg_repaired", "old_irg_repaired")]
    return L, dict(comparisons=cmp, passed=passed, alarms=alarms, switched=switched, kappa=kappa, criteria=criteria,
                   change=change, falls=falls, sources=sources)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uniform", type=Path, help="design-64 run copy with eval/*/d65_irg*")
    p.add_argument("leg", type=Path, help="design-62 run copy with eval/*/d65_irg*")
    p.add_argument("raw54", type=Path, help="design-54 run copy (leg-fault FT, fallback, nominal student, nominal MPPI)")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d49_report.NAMES.update(NAMES)
    rows, result = [], {}
    lines = ["# Go1 회복 감지 문턱 κ를 평가 시작 조건의 기록으로 (설계 65)", ""]
    for name, raw, ref in (("uniform", a.uniform, a.uniform), ("leg", a.leg, a.raw54)):
        L, result[name] = fault(name, raw, ref, rows)
        lines += L + [""]
    result["passed"] = result["uniform"]["passed"] and result["leg"]["passed"]
    lines.insert(2, f"**종합** · {'통과' if result['passed'] else '미통과'} (두 고장 모두 다섯 비교군을 이겨야 통과). guard 기준은 고장별로 아래에 적는다.\n")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    (a.out / "paired.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
