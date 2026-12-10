"""Design 60 report: the FL U(0, 0.10) teacher vs its students (and the FL U(0, 0.05) teacher) under the design-54 protocol
(logs 36-41, FL K_p = 0). Verdict from the registered rule."""
import argparse
import json
from pathlib import Path

import d49_report
import d53_report

LOGS = (36, 37, 38, 39, 40, 41)
NAMES = {"teacher_FL005": "선생 FL U(0, 0.10)", "student_FL005": "학생 FL U(0, 0.10)", "teacher_FL000": "선생 FL U(0, 0.05)",
         "oracle_student": "참 고장 학생 (설계 58)", "nominal_mppi": "정상 재학습 MPPI"}


def renamed(rows, arm):
    for r in rows:
        r["arm"] = arm
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "raw58", "raw54", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d53_report.LOGS = LOGS
    d49_report.NAMES.update(NAMES)
    rows = [r for arm in ("teacher_FL005", "student_FL005", "teacher_FL000") for r in d53_report.rows_of(a.raw, arm)]
    rows += renamed(d53_report.rows_of(a.raw58, "dagger_r6"), "oracle_student")
    rows += d53_report.rows_of(a.raw54, "nominal_mppi")
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in NAMES}
    t, s, mppi = falls["teacher_FL005"], falls["student_FL005"], falls["nominal_mppi"]
    if t <= mppi and t < s:
        verdict = "증류가 원인"
    elif t > mppi:
        verdict = "선생이 원인"
    else:
        verdict = "엇갈림 (선생 ≤ 210 이지만 학생보다 많거나 같음)"
    pair = d53_report.paired("teacher_FL005", "student_FL005", rows, "first_controlled_return")
    lines = ["# Go1 다리 하나 마비: 넓은 범위 선생 확인 (설계 60)", "", f"**판정 규칙 결과** · {verdict}. 기준선: 정상 재학습 MPPI 낙상 {mppi}.", "",
             "## 낙상 (72시험 합)", "", "|정책|낙상|", "|---|---:|"]
    lines += [f"|{NAMES[k]}|{falls[k]}|" for k in NAMES]
    lines += ["", "## 선생 − 학생 FL U(0, 0.10) (로그별 첫 자력 보행 return 차이)", "", "|평균|95% 구간|", "|---:|---:|",
              f"|{pair['mean']:+.2f}|[{pair['lo']:+.2f}, {pair['hi']:+.2f}]|"]
    lines += ["", "## 로그별 낙상 (12시험)", "", "|정책|" + "|".join(f"로그 {l}" for l in LOGS) + "|", "|---|" + "---:|" * 6]
    for k in ("teacher_FL005", "student_FL005", "teacher_FL000"):
        lines.append(f"|{NAMES[k]}|" + "|".join(str(sum(r["active_falls"] for r in rows if r["arm"] == k and r["log"] == l)) for l in LOGS) + "|")
    lines += ["", "## 동작 품질 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in NAMES]
    (a.out / "paired.json").write_text(json.dumps(dict(verdict=verdict, falls=falls, pair=pair), indent=2, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
