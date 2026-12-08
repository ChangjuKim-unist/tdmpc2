"""Design 46 report: stage-1 identification table and stage-2 paired comparisons over logs 18-23."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

LOGS = (18, 19, 20, 21, 22, 23)
T5 = 2.5706  # 95% two-sided t, df = 5
NAMES = {"irg4": "IRG-v4", "dr_student": "DR 학생", "irg3": "IRG-v3 (원래 식별)",
         "irg4_repaired": "IRG-v4", "dr_student_repaired": "DR 학생"}


def trials(raw, arm, log):
    d = json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())
    q = d["protocol"]["quality"]
    out = []
    for i, r in enumerate(d["rows"]):
        out.append(dict(log=log, arm=arm, speed=r["speed"], planner_seed=r["planner_seed"], first_return=r["first_return"],
                        active_falls=r["active_falls"], active_seconds=r["active_seconds"], displacement_m=r["displacement_m"],
                        action_change=q["action_change"][i], torque_abs=q["torque_abs"][i], torque_at_cap=q["torque_at_cap"][i],
                        roll_pitch_rate_rms=q["roll_pitch_rate_rms"][i], initial=r["initial"]))
    g = d["protocol"].get("guard", {})
    sel = None
    if "selected" in g and "active" in g:
        sel = float(np.sum(g["selected"]) / max(np.sum(g["active"]), 1))
    return out, sel


def paired(a, b, rows):
    diffs = []
    for log in LOGS:
        x = [r for r in rows if r["arm"] == a and r["log"] == log]
        y = [r for r in rows if r["arm"] == b and r["log"] == log]
        assert [r["planner_seed"] for r in x] == [r["planner_seed"] for r in y]
        np.testing.assert_allclose([r["initial"] for r in x], [r["initial"] for r in y], atol=1e-5)
        diffs.append(np.mean([r["first_return"] for r in x]) - np.mean([r["first_return"] for r in y]))
    d = np.array(diffs)
    half = T5 * d.std(ddof=1) / np.sqrt(len(d))
    fa = sum(r["active_falls"] for r in rows if r["arm"] == a)
    fb = sum(r["active_falls"] for r in rows if r["arm"] == b)
    return dict(diff=d.tolist(), mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), falls=(fa, fb),
                passed=bool(d.mean() - half > 0 and fa <= fb))


def arm_row(arm, rows, sel):
    x = [r for r in rows if r["arm"] == arm]
    minutes = sum(r["active_seconds"] for r in x) / 60
    m = lambda k: np.mean([r[k] for r in x])
    falls = sum(r["active_falls"] for r in x)
    s = "" if sel is None else f"{100*sel:.0f}"
    return (f"|{NAMES[arm]}|{m('first_return'):.2f}|{falls}|{falls/minutes:.2f}|{m('displacement_m'):.2f}|"
            f"{m('action_change'):.3f}|{m('torque_abs'):.2f}|{100*m('torque_at_cap'):.1f}|{m('roll_pitch_rate_rms'):.3f}|{s}|")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cal = json.loads((a.raw / "calibration.json").read_text())
    lines = ["# Go1 시뮬레이션 보정 식별기 (설계 46)", "", "## 1단계 · 식별", "",
             f"**판정** · {'통과' if cal['stage1_passed'] else '미통과'}. 고른 추정기 {cal['chosen']}, "
             f"교차검증 오차(0.7에서 자름) {cal['cv_error'][cal['chosen']]:.3f}, 시험 로그 6개 중 0.35–0.45 안 {cal['inside_035_045']}개.", "",
             "교차검증 오차 (보정 로그 22개, 시드 벌 A↔B)", "", "|E0 원래 argmin|E1 곡선 대조|E2 argmin 보정|", "|---:|---:|---:|",
             "|" + "|".join(f"{cal['cv_error'][k]:.3f}" for k in ("E0", "E1", "E2")) + "|", "",
             "시험 로그 추정값 (실제 0.40)", "", "|로그|원래 격자 추정|E0|E1|E2|재학습 상한|고장 수용|", "|---|---:|---:|---:|---:|---:|---|"]
    for r in cal["test"]:
        e = r["estimates"]
        lines.append(f"|{r['name'].split('_')[1]}|{r['design36_estimate']:.2f}|{e['E0']:.2f}|{e['E1']:.2f}|{e['E2']:.2f}|"
                     f"{r['retrain_cap']:.2f}|{'예' if r['accepted'] else '아니오'}|")
    lines += ["", "보정 로그별 교차검증 추정 (고른 추정기)", "", "|참값|" + "|".join(["A", "B"]) + "|", "|---:|---:|---:|"]
    by = {}
    for r in cal["cv"][cal["chosen"]]:
        by.setdefault(r["truth"], {})["A" if int(r["name"].split("_")[2]) < 600 else "B"] = r["estimate"]
    for t in sorted(by):
        lines.append(f"|{t:.2f}|{by[t].get('A', float('nan')):.2f}|{by[t].get('B', float('nan')):.2f}|")
    rows, sel = [], {}
    if (a.raw / "finished.txt").exists():
        for arm in NAMES:
            for log in LOGS:
                t, s = trials(a.raw, arm, log)
                rows += t
                if s is not None:
                    sel.setdefault(arm, []).append(s)
        sel = {k: float(np.mean(v)) for k, v in sel.items()}
        main_cmp = paired("irg4", "dr_student", rows)
        side = paired("irg4", "irg3", rows)
        rep = paired("irg4_repaired", "dr_student_repaired", rows)
        head = "|제어기|첫 return|자력 보행 낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|재학습 제어기 선택 (%)|"
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        lines += ["", "## 2단계 · IRG-v4 − DR 학생", "", f"**판정** · {'통과' if main_cmp['passed'] else '미통과'}.", "",
                  "로그별 첫 에피소드 return 차이 (로그당 12시험 평균)", "",
                  "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 IRG-v4 / DR|", "|" + "---:|" * 9,
                  "|" + "|".join(f"{d:+.2f}" for d in main_cmp["diff"]) + f"|{main_cmp['mean']:+.2f}|[{main_cmp['lo']:+.2f}, {main_cmp['hi']:+.2f}]|"
                  f"{main_cmp['falls'][0]} / {main_cmp['falls'][1]}|", "",
                  "## 실제 40% (72시험)", "", head, sep] + [arm_row(k, rows, sel.get(k)) for k in ("irg4", "dr_student", "irg3")]
        lines += ["", "## 보조 · IRG-v4 − IRG-v3 (판정 안 함)", "",
                  "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 v4 / v3|", "|" + "---:|" * 9,
                  "|" + "|".join(f"{d:+.2f}" for d in side["diff"]) + f"|{side['mean']:+.2f}|[{side['lo']:+.2f}, {side['hi']:+.2f}]|"
                  f"{side['falls'][0]} / {side['falls'][1]}|", "",
                  "## 진단 · 실제 100% (고장 회복)", "", head, sep] + [arm_row(k, rows, sel.get(k)) for k in ("irg4_repaired", "dr_student_repaired")]
        lines += ["", f"IRG-v4 − DR 학생 (실제 100%): 평균 {rep['mean']:+.2f}, 구간 [{rep['lo']:+.2f}, {rep['hi']:+.2f}], 낙상 {rep['falls'][0]} / {rep['falls'][1]}."]
        (a.out / "paired.json").write_text(json.dumps(dict(primary=main_cmp, irg4_vs_irg3=side, repaired=rep, guard_selected=sel), indent=2) + "\n")
        with open(a.out / "trials.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    (a.out / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
