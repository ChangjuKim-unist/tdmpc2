"""Design 57 report: PPO teachers vs their distilled students under the same protocol (logs 36-41, FL K_p = 0)."""
import argparse
import json
from pathlib import Path

import d49_report
import d53_report

LOGS = (36, 37, 38, 39, 40, 41)
NAMES = {"teacher_orc240": "참 고장 선생 240", "teacher_orc1000": "참 고장 선생 1000", "teacher_dr1000": "다리 DR 선생 1000",
         "student_orc240": "참 고장 학생 240", "student_orc1000": "참 고장 학생 1000", "student_dr1000": "다리 DR 학생 1000",
         "nominal_mppi": "정상 재학습 MPPI"}
PAIRS = (("teacher_orc240", "student_orc240"), ("teacher_orc1000", "student_orc1000"), ("teacher_dr1000", "student_dr1000"))


def renamed(rows, arm):
    for r in rows:
        r["arm"] = arm
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "raw56", "raw55", "raw54", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d53_report.LOGS = LOGS
    d49_report.NAMES.update(NAMES)
    rows = [r for arm in ("teacher_orc240", "teacher_orc1000", "teacher_dr1000") for r in d53_report.rows_of(a.raw, arm)]
    rows += renamed(d53_report.rows_of(a.raw55, "oracle_student"), "student_orc240")
    rows += renamed(d53_report.rows_of(a.raw56, "oracle_student"), "student_orc1000")
    rows += renamed(d53_report.rows_of(a.raw56, "dr_student"), "student_dr1000")
    rows += d53_report.rows_of(a.raw54, "nominal_mppi")
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in NAMES}
    mppi = falls["nominal_mppi"]
    orc = (falls["teacher_orc240"], falls["teacher_orc1000"])
    if all(f <= mppi for f in orc) and falls["teacher_orc240"] < falls["student_orc240"] and falls["teacher_orc1000"] < falls["student_orc1000"]:
        verdict = "증류가 원인"
    elif all(f > mppi for f in orc):
        verdict = "평가 조건이 원인"
    else:
        verdict = "엇갈림 (1000회 선생으로 판단: " + ("증류가 원인" if orc[1] <= mppi and orc[1] < falls["student_orc1000"] else "평가 조건이 원인") + ")"
    lines = ["# Go1 다리 하나 마비: 선생과 학생 비교 (설계 57)", "", f"**판정 규칙 결과** · {verdict}. 기준선: 정상 재학습 MPPI 낙상 {mppi}.", "",
             "## 낙상 (72시험 합)", "", "|정책|선생|학생|", "|---|---:|---:|"]
    for t, s in PAIRS:
        lines.append(f"|{NAMES[t].replace(' 선생', '')}|{falls[t]}|{falls[s]}|")
    lines += ["", "## 선생 − 학생 (로그별 첫 자력 보행 return 차이)", "", "|비교|평균|95% 구간|", "|---|---:|---:|"]
    pairs = {}
    for t, s in PAIRS:
        r = d53_report.paired(t, s, rows, "first_controlled_return")
        pairs[t] = r
        lines.append(f"|{NAMES[t]} − {NAMES[s]}|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|")
    lines += ["", "## 동작 품질 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in NAMES]
    (a.out / "paired.json").write_text(json.dumps(dict(verdict=verdict, falls=falls, pairs=pairs), indent=2, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
