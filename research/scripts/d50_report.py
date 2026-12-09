"""Design 50 report: IRG-v5 (design 49 runs) vs the four T1 comparators at actual cap 30% on logs 24-29."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d46_report
import d49_report

LOGS = d49_report.LOGS
COMPARATORS = ("ft", "fallback", "nominal_student", "nominal_mppi")
NAMES = {"irg5": "IRG-v5", "ft": "FT (고장 자료만)", "fallback": "consensus fallback", "nominal_student": "정상 재학습 학생",
         "nominal_mppi": "정상 재학습 MPPI", "dr_student": "DR 학생 (설계 49)"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d49_report.NAMES.update(NAMES)
    arms = ("irg5",) + COMPARATORS + ("dr_student",)
    rows = [r for arm in arms for log in LOGS for r in d46_report.trials(a.raw, arm, log)[0]]
    cmp = {c: d49_report.paired("irg5", c, rows) for c in COMPARATORS}
    passed = all(c["passed"] for c in cmp.values())
    lines = ["# Go1 실제 상한 30%에서 IRG-v5와 T1 비교군 (설계 50)", "",
             f"**판정** · {'통과' if passed else '미통과'} (네 비교 모두 구간 하한 > 0 이고 IRG-v5 낙상 ≤ 비교군이어야 통과).", "",
             "## IRG-v5 − 비교군 (로그별 첫 에피소드 return 차이)", "",
             "|비교군|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 IRG / 비교군|통과|",
             "|---|" + "---:|" * 9 + "---|"]
    for c in COMPARATORS:
        r = cmp[c]
        lines.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                     f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
    lines += ["", "## 제어기별 동작 품질 (실제 30%, 72시험)", "", d49_report.HEAD, d49_report.SEP] + \
             [d49_report.arm_row(k, rows) for k in arms]
    lines += ["", "2차 (등록) · 첫 자력 보행 return (제어 시작 후 첫 에피소드)"] + d49_report.controlled(a.raw, arms)[2:]
    out = dict(comparisons=cmp, passed=passed)
    rerun = a.raw / "eval" / "24" / "irg5_rerun" / "planner_eval.json"
    if rerun.exists():
        x = json.loads(rerun.read_text())["rows"]
        y = json.loads((a.raw / "eval" / "24" / "irg5" / "planner_eval.json").read_text())["rows"]
        diff = float(np.mean([u["first_return"] for u in x]) - np.mean([v["first_return"] for v in y]))
        out["rerun_diff"] = diff
        lines += ["", f"재현 점검 · IRG-v5 로그 24 재실행 − 설계 49 실행: 첫 return 평균 차이 {diff:+.3f}, "
                      f"낙상 {sum(u['active_falls'] for u in x)} / {sum(v['active_falls'] for v in y)}."]
    (a.out / "paired.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
