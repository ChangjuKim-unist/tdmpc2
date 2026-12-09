"""Design 54 report: IRG-v7 on the one-leg fault (FL K_p = 0), logs 36-41, vs the DR student and the four T1 comparators on
first-controlled-episode return; identification, guard records, quality, and the fault-free (repaired) diagnostic."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d49_report
import d53_report

LOGS = (36, 37, 38, 39, 40, 41)
COMPARATORS = ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi")
NAMES = {"irg7": "IRG-v7", "dr_student": "다리 DR 학생", "ft": "FT", "fallback": "consensus fallback", "nominal_student": "정상 재학습 학생",
         "nominal_mppi": "정상 재학습 MPPI", "irg7_repaired": "IRG-v7", "dr_student_repaired": "다리 DR 학생"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d53_report.LOGS = LOGS
    d49_report.NAMES.update(NAMES)
    arms = ("irg7",) + COMPARATORS + ("irg7_repaired", "dr_student_repaired")
    rows = [r for arm in arms for r in d53_report.rows_of(a.raw, arm)]
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in arms}
    cmp = {}
    for c in COMPARATORS:
        r = d53_report.paired("irg7", c, rows, "first_controlled_return")
        r["falls"] = (falls["irg7"], falls[c])
        r["passed"] = bool(r["lo"] > 0 and falls["irg7"] <= falls[c])
        cmp[c] = r
    passed = all(r["passed"] for r in cmp.values())
    rep = d53_report.paired("irg7_repaired", "dr_student_repaired", rows, "first_controlled_return")
    cols = "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 IRG / 비교군|통과|"
    lines = ["# Go1 다리 하나 마비: IRG-v7 전체 비교 (설계 54)", "",
             f"**판정** · {'통과' if passed else '미통과'} (다섯 비교 모두 구간 하한 > 0 이고 IRG-v7 낙상 ≤ 비교군이어야 통과).", "",
             "## 식별", "", "|로그|추정 다리|추정 K_p 배율|검증 손실비|수용|", "|---|---|---:|---:|---|"]
    for log in LOGS:
        e = json.loads((a.raw / "logs" / f"test_{log}" / "estimate.json").read_text())
        lines.append(f"|{log}|{e['estimated_leg']}|{e['estimated_k']:.2f}|{e['heldout_ratio']:.4f}|{'예' if e['accepted'] else '아니오'}|")
    lines += ["", "## IRG-v7 − 비교군 (로그별 첫 자력 보행 return 차이, 실제 고장)", "", "|비교군" + cols, "|---|" + "---:|" * 9 + "---|"]
    for c in COMPARATORS:
        r = cmp[c]
        lines.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                     f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
    lines += ["", "## guard 기록", "", "|로그|학생 선택 (고장)|넘어감 (고장, 오경보)|넘어감 (정상)|κ|", "|---|---:|---:|---:|---:|"]
    for log in LOGS:
        g = [json.loads((a.raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"] for arm in ("irg7", "irg7_repaired")]
        if "tripped" not in g[0]:
            lines.append(f"|{log}|기각 (fallback)|—|—|—|")
            continue
        lines.append(f"|{log}|{sum(g[0]['decision'])}/12|{int(np.sum(g[0]['tripped']))}/12|{int(np.sum(g[1]['tripped']))}/12|{g[0]['repair_calibration']['kappa']:.4f}|")
    lines += ["", "## 동작 품질 · 실제 고장 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("irg7",) + COMPARATORS]
    lines += ["", "|제어기|첫 자력 보행 return|첫 에피소드 return|제어 전에 끝난 첫 에피소드|", "|---|---:|---:|---:|"]
    for arm in arms:
        x = [r for r in rows if r["arm"] == arm]
        early = sum(r["first_ticks"] < 30 and abs(r["first_controlled_return"] - r["first_return"]) > 1e-9 for r in x)
        tag = " (정상)" if arm.endswith("_repaired") else ""
        lines.append(f"|{NAMES[arm]}{tag}|{np.mean([r['first_controlled_return'] for r in x]):.2f}|{np.mean([r['first_return'] for r in x]):.2f}|{early}/{len(x)}|")
    lines += ["", "## 진단 · 고장 없음 (회복)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("irg7_repaired", "dr_student_repaired")]
    lines += ["", f"IRG-v7 − 다리 DR 학생 (고장 없음, 첫 자력 보행 return): 평균 {rep['mean']:+.2f}, 구간 [{rep['lo']:+.2f}, {rep['hi']:+.2f}], "
                  f"낙상 {falls['irg7_repaired']} / {falls['dr_student_repaired']}."]
    out = dict(comparisons=cmp, passed=passed, repaired=rep, falls=falls)
    (a.out / "paired.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
