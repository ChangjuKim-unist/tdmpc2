"""Design 47 report: IRG-v5 (narrow-DR student, guard decided once) vs the DR student over logs 18-23."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from d46_report import LOGS, T5, trials, paired

NAMES = {"irg5": "IRG-v5", "dr_student": "DR 학생", "irg5_repaired": "IRG-v5", "dr_student_repaired": "DR 학생"}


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
    p.add_argument("--design46", type=Path, help="design-46 run root, for the DR-student rerun check")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, sel, decisions = [], {}, {}
    for arm in NAMES:
        for log in LOGS:
            t, s = trials(a.raw, arm, log)
            rows += t
            if s is not None:
                sel.setdefault(arm, []).append(s)
            g = json.loads((a.raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["protocol"]["guard"]
            if "decision" in g:
                decisions[(arm, log)] = (sum(g["decision"]), len(g["decision"]), g["calibration"]["tau"],
                                         [w["initial_sum"] for w in g["warm_start"]], int(np.sum(g["changes"])))
    sel = {k: float(np.mean(v)) for k, v in sel.items()}
    main_cmp = paired("irg5", "dr_student", rows)
    rep = paired("irg5_repaired", "dr_student_repaired", rows)
    head = "|제어기|첫 return|자력 보행 낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|재학습 제어기 선택 (%)|"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = ["# Go1 좁은 DR 재학습과 한 번 결정하는 guard (설계 47)", "",
             f"**판정** · IRG-v5 − DR 학생: {'통과' if main_cmp['passed'] else '미통과'}.", "",
             "## 1차 지표 · 첫 에피소드 return 차이 (IRG-v5 − DR 학생, 실제 40%)", "",
             "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 IRG-v5 / DR|", "|" + "---:|" * 9,
             "|" + "|".join(f"{d:+.2f}" for d in main_cmp["diff"]) + f"|{main_cmp['mean']:+.2f}|[{main_cmp['lo']:+.2f}, {main_cmp['hi']:+.2f}]|"
             f"{main_cmp['falls'][0]} / {main_cmp['falls'][1]}|", "",
             "## 실제 40% (72시험)", "", head, sep] + [arm_row(k, rows, sel.get(k)) for k in ("irg5", "dr_student")]
    lines += ["", "## guard 결정 (식별 로그로 한 번)", "", "|로그|조건|재학습 제어기 고른 시험|문턱 τ|식별 로그 50창 합 (0.3 / 0.6 m/s)|시험 중 전환|", "|---|---|---:|---:|---|---:|"]
    for (arm, log), (k, n, tau, sums, ch) in sorted(decisions.items(), key=lambda x: (x[0][0], x[0][1])):
        lines.append(f"|{log}|{'실제 100%' if arm.endswith('repaired') else '실제 40%'}|{k}/{n}|{tau:.3f}|{sums[0]:+.3f} / {sums[1]:+.3f}|{ch}|")
    lines += ["", "## 진단 · 실제 100% (고장 회복)", "", head, sep] + [arm_row(k, rows, sel.get(k)) for k in ("irg5_repaired", "dr_student_repaired")]
    lines += ["", f"IRG-v5 − DR 학생 (실제 100%): 평균 {rep['mean']:+.2f}, 구간 [{rep['lo']:+.2f}, {rep['hi']:+.2f}], 낙상 {rep['falls'][0]} / {rep['falls'][1]}."]
    check = None
    if a.design46:
        diffs = []
        for arm in ("dr_student", "dr_student_repaired"):
            for log in LOGS:
                old, _ = trials(a.design46, arm, log)
                new = [r for r in rows if r["arm"] == arm and r["log"] == log]
                diffs += [abs(x["first_return"] - y["first_return"]) for x, y in zip(old, new)]
        check = dict(max_abs=float(max(diffs)), mean_abs=float(np.mean(diffs)), trials=len(diffs))
        lines += ["", f"DR 학생 재실행 점검 (설계 46과 같은 시드): 시험 {check['trials']}개, 첫 return 차이 평균 {check['mean_abs']:.3f}, 최대 {check['max_abs']:.3f}."]
    (a.out / "paired.json").write_text(json.dumps(dict(primary=main_cmp, repaired=rep, guard_selected=sel, rerun_check=check,
                                                       decisions={f"{k[0]}_{k[1]}": v for k, v in decisions.items()}), indent=2) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
