"""Design 52 report: IRG-v7 (repair check with kappa from the student's own record) at actual cap 30% and 100% on logs 24-29."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d46_report
import d49_report

LOGS = d49_report.LOGS
AT30 = ("dr_student", "ft", "fallback", "nominal_student", "nominal_mppi")
NAMES = {"irg7": "IRG-v7", "irg5": "IRG-v5 (설계 49)", "dr_student": "DR 학생", "ft": "FT", "fallback": "consensus fallback",
         "nominal_student": "정상 재학습 학생", "nominal_mppi": "정상 재학습 MPPI", "irg7_repaired": "IRG-v7",
         "irg5_repaired": "IRG-v5 (설계 49)", "dr_student_repaired": "DR 학생", "fallback_repaired": "consensus fallback 단독"}


def row(name, r):
    return (f"|{name}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
            f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")


def trips(raw, arm):
    out = []
    for log in LOGS:
        g = json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"]
        if "tripped" not in g:
            out.append(f"|{log}|기각 (fallback)|—|—|—|")
            continue
        t = np.array(g["trip_tick"])[np.array(g["tripped"], bool)] * 0.02
        out.append(f"|{log}|{sum(g['decision'])}/{len(g['decision'])}|{int(np.sum(g['tripped']))}/{len(g['tripped'])}|" +
                   (f"{np.median(t):.1f}|" if len(t) else "—|") + (f"{g['repair_calibration']['kappa']:.4f}|" if "repair_calibration" in g else "—|"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d49_report.NAMES.update(NAMES)
    arms = ("irg7", "irg5") + AT30 + ("irg7_repaired", "irg5_repaired", "dr_student_repaired", "fallback_repaired")
    rows = [r for arm in arms for log in LOGS for r in d46_report.trials(a.raw, arm, log)[0]]
    c30 = {c: d49_report.paired("irg7", c, rows) for c in AT30}
    c100 = d49_report.paired("irg7_repaired", "irg5_repaired", rows)
    pass30, pass100 = all(c["passed"] for c in c30.values()), c100["passed"]
    vs_dr100 = d49_report.paired("irg7_repaired", "dr_student_repaired", rows)
    vs_v5 = d49_report.paired("irg7", "irg5", rows)
    cols = "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 앞 / 뒤|통과|"
    sep = "|---|" + "---:|" * 9 + "---|"
    lines = ["# Go1 IRG-v7: 학생 자신의 기록으로 κ 보정 (설계 52)", "",
             f"**판정** · {'통과' if pass30 and pass100 else '미통과'} (실제 30% {'통과' if pass30 else '미통과'}, 실제 100% {'통과' if pass100 else '미통과'}).", "",
             "## 실제 30% · IRG-v7 − 비교군 (로그별 첫 에피소드 return 차이)", "", "|비교군" + cols, sep] + \
            [row(NAMES[c], c30[c]) for c in AT30] + \
            ["", "## 실제 100% · IRG-v7 − IRG-v5 (로그별 첫 에피소드 return 차이)", "", "|비교" + cols, sep, row("IRG-v7 − IRG-v5", c100), "",
             "보조 (판정 안 함)", "", "|비교" + cols, sep, row("100%: IRG-v7 − DR 학생", vs_dr100), row("30%: IRG-v7 − IRG-v5", vs_v5),
             "", "## 회복 감지 기록", "", "학생 선택은 시작 결정에서 학생을 고른 시험 수, 넘어감은 fallback으로 넘어간 시험 수, 시각은 넘어간 시험의 중앙값(초)이다.", "",
             "### 실제 30% (넘어가면 오경보)", "", "|로그|학생 선택|넘어감|넘어간 시각 (s)|κ|", "|---|---:|---:|---:|---:|"] + trips(a.raw, "irg7") + \
            ["", "### 실제 100% (넘어가야 한다)", "", "|로그|학생 선택|넘어감|넘어간 시각 (s)|κ|", "|---|---:|---:|---:|---:|"] + trips(a.raw, "irg7_repaired") + \
            ["", "## 동작 품질 · 실제 30%", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("irg7", "irg5") + AT30] + \
            ["", "## 동작 품질 · 실제 100%", "", d49_report.HEAD, d49_report.SEP] + \
            [d49_report.arm_row(k, rows) for k in ("irg7_repaired", "irg5_repaired", "dr_student_repaired", "fallback_repaired")] + \
            ["", "2차 · 첫 자력 보행 return (실제 30%)"] + d49_report.controlled(a.raw, ("irg7", "irg5") + AT30)[2:] + \
            ["", "2차 · 첫 자력 보행 return (실제 100%)"] + \
            d49_report.controlled(a.raw, ("irg7_repaired", "irg5_repaired", "dr_student_repaired", "fallback_repaired"))[2:]
    lines += ["", "## κ 비교 (설계 51의 식별 자료 D 대 설계 52의 학생 자신의 기록)", "", "|로그|κ (D)|κ (학생 기록)|", "|---|---:|---:|"]
    for log in LOGS:
        k = [json.loads((a.raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"].get("repair_calibration", {}).get("kappa")
             for arm in ("irg6", "irg7")]
        lines.append(f"|{log}|" + "|".join("—" if v is None else f"{v:.4f}" for v in k) + "|")
    out = dict(at30=c30, at100=c100, passed30=pass30, passed100=pass100, irg7_vs_dr_100=vs_dr100, irg7_vs_irg5_30=vs_v5)
    (a.out / "paired.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
