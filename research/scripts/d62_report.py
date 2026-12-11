"""Design 62 report: IRG-v7c from teachers trained with the evaluation hold (D61_TASK, D62_HOLD) with the design-58 distillation vs the five comparators
(leg-DR student from the task-matched DR teacher; FT, fallback, nominal student and nominal MPPI from design 54) on first-controlled-
episode return, logs 36-41, with teacher checks, per-log fall sources, design-61 teacher references, design-59 references and fault-free diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d49_report
import d53_report

LOGS = (36, 37, 38, 39, 40, 41)
COMPARATORS = ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi")
NAMES = {"irg7c": "IRG-v7c (설계 62 선생)", "oracle_student": "참 고장 학생 (설계 58)",
         "dr_student": "다리 DR 학생 (설계 62 선생)",
         "irg7c_240": "IRG-v7c (이전 선생, 설계 59)", "oracle_240": "다리 DR 학생 (이전 선생, 설계 59)",
         "teacher_FL000": "선생 FL U(0, 0.05)", "teacher_FL005": "선생 FL U(0, 0.10)",
         "teacher_dr": "다리 DR 선생",
         "ft": "FT", "fallback": "consensus fallback", "nominal_student": "정상 재학습 학생", "nominal_mppi": "정상 재학습 MPPI",
         "irg7c_repaired": "IRG-v7c (설계 62 선생)", "dr_student_repaired": "다리 DR 학생 (설계 62 선생)"}


def renamed(rows, arm):
    for r in rows:
        r["arm"] = arm
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, help="design-62 raw")
    p.add_argument("raw61", type=Path)
    p.add_argument("raw59", type=Path)
    p.add_argument("raw58", type=Path)
    p.add_argument("raw54", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d53_report.LOGS = LOGS
    d49_report.NAMES.update(NAMES)
    rows = [r for arm in ("irg7c", "irg7c_repaired", "dr_student", "dr_student_repaired", "teacher_FL000", "teacher_FL005", "teacher_dr") for r in d53_report.rows_of(a.raw, arm)]
    rows += [r for arm in COMPARATORS[1:] for r in d53_report.rows_of(a.raw54, arm)]
    rows += renamed(d53_report.rows_of(a.raw58, "dagger_r6"), "oracle_student")
    rows += renamed(d53_report.rows_of(a.raw59, "irg7c"), "irg7c_240") + renamed(d53_report.rows_of(a.raw59, "dr_student"), "oracle_240")
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in {r["arm"] for r in rows}}
    cmp = {}
    for c in COMPARATORS:
        r = d53_report.paired("irg7c", c, rows, "first_controlled_return")
        r["falls"] = (falls["irg7c"], falls[c])
        r["passed"] = bool(r["lo"] > 0 and falls["irg7c"] <= falls[c])
        cmp[c] = r
    passed = all(r["passed"] for r in cmp.values())
    cols = "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 IRG / 비교군|통과|"
    lines = ["# Go1 다리 하나 마비: 리셋 정지 구간을 넣은 선생으로 IRG-v7c 다시 비교 (설계 62)", "",
             f"**판정** · {'통과' if passed else '미통과'} (다섯 비교 모두 구간 하한 > 0 이고 IRG-v7c 낙상 ≤ 비교군이어야 통과).", "",
             "## IRG-v7c − 비교군 (로그별 첫 자력 보행 return 차이, 실제 고장)", "", "|비교군" + cols, "|---|" + "---:|" * 9 + "---|"]
    for c in COMPARATORS:
        r = cmp[c]
        lines.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                     f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
    lines += ["", "## 선생 효과 (설계 62 − 설계 59, 같은 로그·시험, 판정 안 함)", "", "|비교|평균|95% 구간|낙상 설계 62 / 설계 59|", "|---|---:|---:|---|"]
    effect = {}
    for new, old in (("irg7c", "irg7c_240"), ("dr_student", "oracle_240")):
        r = d53_report.paired(new, old, rows, "first_controlled_return")
        effect[new] = r
        lines.append(f"|{NAMES[new]} − {NAMES[old]}|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{falls[new]} / {falls[old]}|")
    lines += ["", "## 선생 점검 (직접 행동, 72시험 낙상, 판정 안 함)", "", "|선생|설계 61 낙상|설계 62 낙상|설계 62 첫 return|", "|---|---:|---:|---:|"]
    for k in ("teacher_FL000", "teacher_FL005", "teacher_dr"):
        rs = [r for r in rows if r["arm"] == k]
        lines.append(f"|{NAMES[k]}|{sum(r['active_falls'] for r in d53_report.rows_of(a.raw61, k))}|{falls[k]}|{np.mean([r['first_controlled_return'] for r in rs]):.2f}|")
    lines += ["", "## IRG-v7c 로그별 낙상 (12시험)", "", "|" + "|".join(f"로그 {l}" for l in LOGS) + "|", "|" + "---:|" * 6,
              "|" + "|".join(str(sum(r["active_falls"] for r in rows if r["arm"] == "irg7c" and r["log"] == l)) for l in LOGS) + "|"]
    lines += ["", "## guard 기록", "", "|로그|학생 선택 (고장)|넘어감 (고장, 오경보)|넘어감 (정상)|κ|", "|---|---:|---:|---:|---:|"]
    for log in LOGS:
        g = [json.loads((a.raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"] for arm in ("irg7c", "irg7c_repaired")]
        if "tripped" not in g[0]:
            lines.append(f"|{log}|기각 (fallback)|—|—|—|")
            continue
        lines.append(f"|{log}|{sum(g[0]['decision'])}/12|{int(np.sum(g[0]['tripped']))}/12|{int(np.sum(g[1]['tripped']))}/12|{g[0]['repair_calibration']['kappa']:.4f}|")
    shown = ("irg7c", "oracle_student", "irg7c_240", "oracle_240") + COMPARATORS
    lines += ["", "## 동작 품질 · 실제 고장 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in shown]
    lines += ["", "## 진단 · 고장 없음", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("irg7c_repaired", "dr_student_repaired")]
    out = dict(comparisons=cmp, passed=passed, distillation_effect=effect, falls=falls)
    (a.out / "paired.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
