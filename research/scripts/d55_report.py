"""Design 55 report: stage 1 (calibrated leg-severity identification: calibration curves, cross-validation, test estimates)
and stage 2 (IRG-v7c vs the five design-54 comparators on first-controlled-episode return, logs 36-41), with the true-fault
student and fault-free diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d49_report
import d53_report

LOGS = (36, 37, 38, 39, 40, 41)
COMPARATORS = ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi")
NAMES = {"irg7c": "IRG-v7c", "irg7c_repaired": "IRG-v7c", "oracle_student": "참 고장 학생", "irg7": "IRG-v7 (설계 54)",
         "dr_student": "다리 DR 학생", "ft": "FT", "fallback": "consensus fallback", "nominal_student": "정상 재학습 학생",
         "nominal_mppi": "정상 재학습 MPPI"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, help="design-55 raw (calibration.json, logs/, eval/)")
    p.add_argument("raw54", type=Path, help="design-54 raw (comparator evals)")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d53_report.LOGS = LOGS
    d49_report.NAMES.update(NAMES)
    cal = json.loads((a.raw / "calibration.json").read_text())
    s1 = cal["stage1_passed"]
    lines = ["# Go1 다리 하나 마비: 보정 식별과 IRG-v7c (설계 55)", ""]
    lines += ["## 1단계 · 마비 정도 식별", "", f"**판정** · {'통과' if s1 else '미통과'} (교차검증 오차 {cal['cv_error']:.3f}, 기준 ≤ 0.125; "
              f"시험 로그 추정 ≤ 0.125인 수 {cal['near_truth']}/6, 기준 ≥ 5).", "",
              "보정 로그 곡선 · FL 후보별 log(후보 손실 / 정상 손실), 참 배율별", "",
              "|보정 로그|참 배율|FL 0|FL 0.25|FL 0.5|FL 0.75|손실 최소 후보|", "|---|---:|---:|---:|---:|---:|---|"]
    for key, v in sorted(cal["calibration"].items(), key=lambda kv: (kv[0][0], float(kv[0][1:]))):
        lines.append(f"|{key[0]} {v['seed']}|{float(key[1:]):.2f}|" + "|".join(f"{x:+.4f}" for x in v["curve"]) + f"|{v['argmin'][0]} {v['argmin'][1]}|")
    lines += ["", "교차검증 · 한 벌로 템플릿을 만들어 다른 벌을 읽음", "", "|템플릿|읽은 벌|참 배율|추정|", "|---|---|---:|---:|"]
    lines += [f"|{r['fit']}|{r['held']}|{r['truth']:.2f}|{r['estimate']:.2f}|" for r in cal["cv"]]
    lines += ["", "시험 로그 (참값 FL 0)", "", "|로그|다리|보정 추정 배율|설계 54 추정|FL 0|FL 0.25|FL 0.5|FL 0.75|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for log in LOGS:
        t = cal["tests"][str(log)]
        lines.append(f"|{log}|{t['leg']}|{t['k']:.2f}|{t['d54_k']:.2f}|" + "|".join(f"{x:+.4f}" for x in t["curve"]) + "|")
    rows54 = [r for arm in ("irg7",) + COMPARATORS for r in d53_report.rows_of(a.raw54, arm)]
    arms55 = [arm for arm in ("irg7c", "irg7c_repaired", "oracle_student") if all((a.raw / "eval" / str(l) / arm / "planner_eval.json").exists() for l in LOGS)]
    rows = rows54 + [r for arm in arms55 for r in d53_report.rows_of(a.raw, arm)]
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in {r["arm"] for r in rows}}
    out = dict(stage1=cal, falls=falls)
    if "oracle_student" in arms55:
        lines += ["", "## 진단 · 참 고장 학생 − 비교군 (식별이 완벽할 때의 상한, 판정 안 함)", "",
                  "|비교군|평균|95% 구간|낙상 참 고장 학생 / 비교군|", "|---|---:|---:|---|"]
        for c in ("irg7",) + COMPARATORS:
            r = d53_report.paired("oracle_student", c, rows, "first_controlled_return")
            lines.append(f"|{NAMES[c]}|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{falls['oracle_student']} / {falls[c]}|")
    if "irg7c" in arms55:
        cmp = {}
        for c in COMPARATORS:
            r = d53_report.paired("irg7c", c, rows, "first_controlled_return")
            r["falls"] = (falls["irg7c"], falls[c])
            r["passed"] = bool(r["lo"] > 0 and falls["irg7c"] <= falls[c])
            cmp[c] = r
        passed = all(r["passed"] for r in cmp.values())
        out.update(comparisons=cmp, passed=passed)
        cols = "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 IRG / 비교군|통과|"
        lines += ["", "## 2단계 · IRG-v7c − 비교군 (로그별 첫 자력 보행 return 차이, 실제 고장)", "",
                  f"**판정** · {'통과' if passed else '미통과'} (다섯 비교 모두 구간 하한 > 0 이고 IRG-v7c 낙상 ≤ 비교군이어야 통과).", "",
                  "|비교군" + cols, "|---|" + "---:|" * 9 + "---|"]
        for c in COMPARATORS:
            r = cmp[c]
            lines.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                         f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
        lines += ["", "## guard 기록", "", "|로그|학생 선택 (고장)|넘어감 (고장, 오경보)|넘어감 (정상)|κ|", "|---|---:|---:|---:|---:|"]
        for log in LOGS:
            g = [json.loads((a.raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"] for arm in ("irg7c", "irg7c_repaired")]
            if "tripped" not in g[0]:
                lines.append(f"|{log}|기각 (fallback)|—|—|—|")
                continue
            lines.append(f"|{log}|{sum(g[0]['decision'])}/12|{int(np.sum(g[0]['tripped']))}/12|{int(np.sum(g[1]['tripped']))}/12|{g[0]['repair_calibration']['kappa']:.4f}|")
    shown = [k for k in ("irg7c", "oracle_student", "irg7") + COMPARATORS if k in falls]
    lines += ["", "## 동작 품질 · 실제 고장 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in shown]
    if "irg7c_repaired" in arms55:
        lines += ["", "## 진단 · 고장 없음", "", d49_report.HEAD, d49_report.SEP, d49_report.arm_row("irg7c_repaired", rows)]
    (a.out / "paired.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
