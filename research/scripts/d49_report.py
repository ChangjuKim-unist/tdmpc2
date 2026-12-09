"""Design 49 report (actual cap 30%, logs 24-29): stage A headroom check and stage B IRG-v5 vs the DR student."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import d46_report

LOGS = (24, 25, 26, 27, 28, 29)
T5 = 2.5706
NAMES = {"irg5": "IRG-v5", "dr_student": "DR 학생", "est30": "고정 30% 학생 (설계 43)",
         "irg5_repaired": "IRG-v5", "dr_student_repaired": "DR 학생"}
HEAD = "|제어기|첫 return|자력 보행 낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|"
SEP = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
COLS = "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 앞 / 뒤|"


def paired(a, b, rows):
    d46_report.LOGS = LOGS
    return d46_report.paired(a, b, rows)


def arm_row(arm, rows):
    x = [r for r in rows if r["arm"] == arm]
    minutes = sum(r["active_seconds"] for r in x) / 60
    m = lambda k: np.mean([r[k] for r in x])
    falls = sum(r["active_falls"] for r in x)
    return (f"|{NAMES[arm]}|{m('first_return'):.2f}|{falls}|{falls/minutes:.2f}|{m('displacement_m'):.2f}|"
            f"{m('action_change'):.3f}|{m('torque_abs'):.2f}|{100*m('torque_at_cap'):.1f}|{m('roll_pitch_rate_rms'):.3f}|")


def controlled(raw, arms):
    """Unregistered (execution record): mean first-controlled-episode return; at actual 30% most first episodes end before control."""
    out = ["", "등록 안 함 · 첫 자력 보행 return (제어 시작 후 첫 에피소드) 과 제어 전 종료 시험 수", "",
           "|제어기|첫 자력 보행 return|첫 에피소드 return|제어 전에 끝난 첫 에피소드|", "|---|---:|---:|---:|"]
    for arm in arms:
        rs = [r for log in LOGS for r in json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())["rows"]]
        early = sum(r["first_ticks"] < 30 and abs(r["first_controlled_return"] - r["first_return"]) > 1e-9 for r in rs)
        out.append(f"|{NAMES[arm]}|{np.mean([r['first_controlled_return'] for r in rs]):.2f}|{np.mean([r['first_return'] for r in rs]):.2f}|{early}/{len(rs)}|")
    return out


def ci(c):
    return ("|" + "|".join(f"{d:+.2f}" for d in c["diff"]) + f"|{c['mean']:+.2f}|[{c['lo']:+.2f}, {c['hi']:+.2f}]|"
            f"{c['falls'][0]} / {c['falls'][1]}|")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    load = lambda arm: [r for log in LOGS for r in d46_report.trials(a.raw, arm, log)[0]]
    rows += load("est30") + load("dr_student")
    head = paired("est30", "dr_student", rows)
    lines = ["# Go1 실제 상한 30% 비교 (설계 49)", "", "## A단계 · 여유 점검 (고정 30% 학생 − DR 학생)", "",
             f"**판정** · {'통과: B단계 진행' if head['passed'] else '미통과: B단계 중단'}.", "", COLS, "|" + "---:|" * 9, ci(head), "",
             HEAD, SEP] + [arm_row(k, rows) for k in ("est30", "dr_student")] + controlled(a.raw, ("est30", "dr_student"))
    out = dict(stageA=head)
    if (a.raw / "finished.txt").exists():
        rows += load("irg5") + load("irg5_repaired") + load("dr_student_repaired")
        cal = json.loads((a.raw / "calibration.json").read_text())
        main_cmp = paired("irg5", "dr_student", rows)
        rep = paired("irg5_repaired", "dr_student_repaired", rows)
        side = paired("irg5", "est30", rows)
        lines += ["", "## B단계 · 식별 (실제 0.30)", "", "|로그|원래 격자 추정|E1 보정 추정|재학습 상한|고장 수용|", "|---|---:|---:|---:|---|"]
        for r in cal["test"]:
            lines.append(f"|{r['name'].split('_')[1]}|{r['design36_estimate']:.2f}|{r['estimates']['E1']:.2f}|{r['retrain_cap']:.2f}|"
                         f"{'예' if r['accepted'] else '아니오'}|")
        retrain = (a.raw / "retrain_jobs.txt").read_text().split("\n")
        lines += ["", "재학습 범위: " + "; ".join(" ".join(j.split()[1:3]) for j in retrain if j.strip()), "",
                  "## B단계 · IRG-v5 − DR 학생 (실제 30%)", "", f"**판정** · {'통과' if main_cmp['passed'] else '미통과'}.", "",
                  COLS, "|" + "---:|" * 9, ci(main_cmp), "", HEAD, SEP] + [arm_row(k, rows) for k in ("irg5", "dr_student")] + \
                 controlled(a.raw, ("irg5", "dr_student", "est30"))
        dec = []
        for log in LOGS:
            g = json.loads((a.raw / "eval" / str(log) / "irg5" / "planner_eval.json").read_text())["protocol"]["guard"]
            if "decision" in g:
                dec.append(f"|{log}|{sum(g['decision'])}/{len(g['decision'])}|{int(np.sum(g['changes']))}|")
            else:
                dec.append(f"|{log}|기각 (fallback)|—|")
        lines += ["", "guard 결정 (실제 30%)", "", "|로그|학생을 고른 시험|시험 중 전환|", "|---|---:|---:|"] + dec
        lines += ["", f"보조 · IRG-v5 − 고정 30% 학생 (판정 안 함): 평균 {side['mean']:+.2f}, 구간 [{side['lo']:+.2f}, {side['hi']:+.2f}], 낙상 {side['falls'][0]} / {side['falls'][1]}.",
                  "", "## 진단 · 실제 100% (고장 회복)", "", HEAD, SEP] + [arm_row(k, rows) for k in ("irg5_repaired", "dr_student_repaired")]
        lines += ["", f"IRG-v5 − DR 학생 (실제 100%): 평균 {rep['mean']:+.2f}, 구간 [{rep['lo']:+.2f}, {rep['hi']:+.2f}], 낙상 {rep['falls'][0]} / {rep['falls'][1]}."]
        out.update(primary=main_cmp, repaired=rep, irg5_vs_est30=side)
        (a.out / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    (a.out / "paired.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
