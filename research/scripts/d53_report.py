"""Design 53 report (stage A, one-leg fault FL K_p = 0): eligibility of the fault for the unadapted MPPI and headroom
(true-fault student vs leg-DR student) on first-controlled-episode return."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d46_report
import d49_report

LOGS = (30, 31, 32, 33, 34, 35)
T5 = 2.5706
NAMES = {"mppi": "미적응 MPPI", "oracle_student": "참 고장 학생", "dr_student": "다리 DR 학생"}


def rows_of(raw, arm):
    out = []
    for log in LOGS:
        d = json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())
        q = d["protocol"]["quality"]
        for i, r in enumerate(d["rows"]):
            out.append(dict(log=log, arm=arm, speed=r["speed"], planner_seed=r["planner_seed"], first_return=r["first_return"],
                            first_controlled_return=r["first_controlled_return"], first_ticks=r["first_ticks"],
                            active_falls=r["active_falls"], active_seconds=r["active_seconds"], displacement_m=r["displacement_m"],
                            action_change=q["action_change"][i], torque_abs=q["torque_abs"][i], torque_at_cap=q["torque_at_cap"][i],
                            roll_pitch_rate_rms=q["roll_pitch_rate_rms"][i], initial=r["initial"]))
    return out


def paired(a, b, rows, key):
    diffs = []
    for log in LOGS:
        x = [r for r in rows if r["arm"] == a and r["log"] == log]
        y = [r for r in rows if r["arm"] == b and r["log"] == log]
        assert [r["planner_seed"] for r in x] == [r["planner_seed"] for r in y]
        np.testing.assert_allclose([r["initial"] for r in x], [r["initial"] for r in y], atol=1e-5)
        diffs.append(np.mean([r[key] for r in x]) - np.mean([r[key] for r in y]))
    d = np.array(diffs)
    half = T5 * d.std(ddof=1) / np.sqrt(len(d))
    return dict(diff=d.tolist(), mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    arms = ("mppi", "oracle_student", "dr_student")
    rows = [r for arm in arms for r in rows_of(a.raw, arm)]
    per_min = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) / (sum(r["active_seconds"] for r in rows if r["arm"] == arm) / 60) for arm in arms}
    eligible = per_min["mppi"] >= 1.0
    head = paired("oracle_student", "dr_student", rows, "first_controlled_return")
    side = paired("oracle_student", "dr_student", rows, "first_return")
    headroom = head["lo"] > 0
    d49_report.NAMES.update(NAMES)
    lines = ["# Go1 다리 하나 마비 A단계: 적격성과 여유 (설계 53)", "",
             f"**판정** · {'통과' if eligible and headroom else '미통과'} (적격 {'예' if eligible else '아니오'}, 여유 {'예' if headroom else '아니오'}).", "",
             f"적격성 · 미적응 MPPI의 분당 낙상 {per_min['mppi']:.2f} (기준 ≥ 1).", "",
             "## 여유 · 참 고장 학생 − 다리 DR 학생 (로그별 첫 자력 보행 return 차이)", "",
             "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|", "|" + "---:|" * 8,
             "|" + "|".join(f"{d:+.2f}" for d in head["diff"]) + f"|{head['mean']:+.2f}|[{head['lo']:+.2f}, {head['hi']:+.2f}]|", "",
             f"2차 · 첫 에피소드 return 차이: 평균 {side['mean']:+.2f}, 구간 [{side['lo']:+.2f}, {side['hi']:+.2f}].", "",
             "## 제어기별 (실제 고장, 72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in arms]
    lines += ["", "|제어기|첫 자력 보행 return|제어 전에 끝난 첫 에피소드|", "|---|---:|---:|"]
    for arm in arms:
        x = [r for r in rows if r["arm"] == arm]
        early = sum(r["first_ticks"] < 30 and abs(r["first_controlled_return"] - r["first_return"]) > 1e-9 for r in x)
        lines.append(f"|{NAMES[arm]}|{np.mean([r['first_controlled_return'] for r in x]):.2f}|{early}/{len(x)}|")
    out = dict(falls_per_minute=per_min, eligible=eligible, headroom=head, first_return=side, passed=bool(eligible and headroom))
    (a.out / "paired.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
