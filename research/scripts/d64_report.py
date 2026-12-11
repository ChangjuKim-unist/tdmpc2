"""Design 64 report: IRG-v7c on the uniform gain loss vs the five comparators (drmix DR student, FT, consensus fallback,
nominal student, nominal MPPI) on first-controlled-episode return, the run's six logs, with identification, guard, falls
by source and fault-free diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d49_report
import d53_report

COMPARATORS = ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi")
NAMES = {"irg7": "IRG-v7c", "dr_student": "DR 학생 (초록 gain 무작위화)", "ft": "FT", "fallback": "consensus fallback",
         "nominal_student": "정상 재학습 학생", "nominal_mppi": "정상 재학습 MPPI",
         "irg7_repaired": "IRG-v7c", "dr_student_repaired": "DR 학생 (초록 gain 무작위화)"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, help="design-64 run copy (eval/, logs/, calibration.json, severity.txt, test_logs.txt)")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    logs = tuple(int(x) for x in (a.raw / "test_logs.txt").read_text().split())
    k_true = float((a.raw / "severity.txt").read_text())
    d53_report.LOGS = logs
    d49_report.NAMES.update(NAMES)
    arms = ("irg7", "irg7_repaired") + COMPARATORS + ("dr_student_repaired",)
    rows = [r for arm in arms for r in d53_report.rows_of(a.raw, arm)]
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in arms}
    cmp = {}
    for c in COMPARATORS:
        r = d53_report.paired("irg7", c, rows, "first_controlled_return")
        r["falls"] = (falls["irg7"], falls[c])
        r["passed"] = bool(r["lo"] > 0 and falls["irg7"] <= falls[c])
        cmp[c] = r
    passed = all(r["passed"] for r in cmp.values())
    cal = json.loads((a.raw / "calibration.json").read_text())
    lines = [f"# Go1 모든 관절 gain 감소 (K_p × {k_true}): IRG-v7c 전체 비교 (설계 64)", "",
             f"**판정** · {'통과' if passed else '미통과'} (다섯 비교 모두 구간 하한 > 0 이고 IRG-v7c 낙상 ≤ 비교군이어야 통과).", "",
             "## 식별 (두 고장 가족 후보, 균일 가족은 보정 곡선으로 읽음)", "",
             f"교차검증 오차 {cal['cv_error']:.3f}, 정상 보정 로그 기각 {cal['nominal_calibration_rejected']}/2.", "",
             "|로그|가족 (argmin)|보정 추정|검증 손실비|수용|", "|---|---|---:|---:|---|"]
    for log in logs:
        t = cal["tests"][str(log)]
        lines.append(f"|{log}|{t['leg']}|{t['k']:.2f}|{t['heldout_ratio']:.4f}|{'예' if t['accepted'] else '아니오'}|")
    leg = []
    for log in (36, 37, 38, 39, 40, 41):
        f = a.raw / "logs" / f"leg_{log}" / "estimate.json"
        if f.exists():
            e = json.loads(f.read_text())
            leg.append(f"{log}: {e['estimated_leg']} {e['estimated_k']}")
    if leg:
        lines += ["", "참고 · 설계 54의 FL K_p = 0 로그를 같은 두 가족 후보로 식별: " + ", ".join(leg) + "."]
    cols = "|" + "|".join(f"로그 {l}" for l in logs) + "|평균|95% 구간|낙상 IRG / 비교군|통과|"
    lines += ["", "## IRG-v7c − 비교군 (로그별 첫 자력 보행 return 차이, 실제 고장)", "", "|비교군" + cols, "|---|" + "---:|" * 9 + "---|"]
    for c in COMPARATORS:
        r = cmp[c]
        lines.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                     f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
    lines += ["", "## IRG-v7c 로그별 낙상 (12시험)", "", "|" + "|".join(f"로그 {l}" for l in logs) + "|", "|" + "---:|" * 6,
              "|" + "|".join(str(sum(r["active_falls"] for r in rows if r["arm"] == "irg7" and r["log"] == l)) for l in logs) + "|"]
    lines += ["", "## guard 기록", "", "|로그|학생 선택 (고장)|넘어감 (고장, 오경보)|넘어감 (정상)|κ|", "|---|---:|---:|---:|---:|"]
    source = {"student": [0, 0], "fallback_start": [0, 0], "tripped": [0, 0]}
    for log in logs:
        d = [json.loads((a.raw / "eval" / str(log) / arm / "planner_eval.json").read_text()) for arm in ("irg7", "irg7_repaired")]
        g = [x["protocol"]["guard"] for x in d]
        if "tripped" not in g[0]:
            lines.append(f"|{log}|기각 (fallback)|—|—|—|")
            for r in d[0]["rows"]:
                source["fallback_start"][0] += 1; source["fallback_start"][1] += r["active_falls"]
            continue
        for i, r in enumerate(d[0]["rows"]):
            k = "student" if g[0]["decision"][i] and not g[0]["tripped"][i] else ("tripped" if g[0]["decision"][i] else "fallback_start")
            source[k][0] += 1; source[k][1] += r["active_falls"]
        lines.append(f"|{log}|{sum(g[0]['decision'])}/12|{int(np.sum(g[0]['tripped']))}/12|{int(np.sum(g[1]['tripped']))}/12|{g[0]['repair_calibration']['kappa']:.4f}|")
    lines += ["", "## IRG-v7c 낙상 출처", "", "|출처|시험 수|낙상|", "|---|---:|---:|",
              f"|학생으로 끝까지|{source['student'][0]}|{source['student'][1]}|",
              f"|시작 결정이 fallback|{source['fallback_start'][0]}|{source['fallback_start'][1]}|",
              f"|회복 감지로 넘어감 (오경보)|{source['tripped'][0]}|{source['tripped'][1]}|"]
    lines += ["", "## 동작 품질 · 실제 고장 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("irg7",) + COMPARATORS]
    lines += ["", "## 진단 · 고장 없음", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("irg7_repaired", "dr_student_repaired")]
    out = dict(comparisons=cmp, passed=passed, falls=falls, fall_sources=source, k_true=k_true, logs=logs)
    (a.out / "paired.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
