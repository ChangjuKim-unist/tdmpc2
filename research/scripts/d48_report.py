"""Design 48 report: MPPI on the IRG-distilled vs the DR-distilled world model over logs 18-23, with the
design-47 student results beside them for the form comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from d46_report import LOGS, trials, paired

NAMES = {"irg_wm": "IRG (world model + MPPI)", "dr_wm": "DR (world model + MPPI)",
         "irg_wm_repaired": "IRG (world model + MPPI)", "dr_wm_repaired": "DR (world model + MPPI)",
         "irg5": "IRG-v5 (학생 정책, 설계 47)", "dr_student": "DR 학생 (설계 47)"}
HEAD = "|제어기|첫 return|자력 보행 낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|"
SEP = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"


def arm_row(arm, rows):
    x = [r for r in rows if r["arm"] == arm]
    minutes = sum(r["active_seconds"] for r in x) / 60
    m = lambda k: np.mean([r[k] for r in x])
    falls = sum(r["active_falls"] for r in x)
    return (f"|{NAMES[arm]}|{m('first_return'):.2f}|{falls}|{falls/minutes:.2f}|{m('displacement_m'):.2f}|"
            f"{m('action_change'):.3f}|{m('torque_abs'):.2f}|{100*m('torque_at_cap'):.1f}|{m('roll_pitch_rate_rms'):.3f}|")


def ci_line(name, c):
    return ("|" + "|".join(f"{d:+.2f}" for d in c["diff"]) + f"|{c['mean']:+.2f}|[{c['lo']:+.2f}, {c['hi']:+.2f}]|"
            f"{c['falls'][0]} / {c['falls'][1]}|")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--design47", type=Path, required=True, help="design-47 run root (student arms)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in ("irg_wm", "dr_wm", "irg_wm_repaired", "dr_wm_repaired"):
        for log in LOGS:
            rows += trials(a.raw, arm, log)[0]
    ref = []
    for arm in ("irg5", "dr_student"):
        for log in LOGS:
            ref += trials(a.design47, arm, log)[0]
    main_cmp = paired("irg_wm", "dr_wm", rows)
    rep = paired("irg_wm_repaired", "dr_wm_repaired", rows)
    both = rows + ref
    form_irg = paired("irg_wm", "irg5", both)
    cols = "|" + "|".join(f"로그 {l}" for l in LOGS) + "|평균|95% 구간|낙상 앞 / 뒤|"
    lines = ["# Go1 초록 방식 비교: 증류 world model + MPPI (설계 48)", "",
             f"**판정** · IRG − DR (둘 다 world model + MPPI): {'통과' if main_cmp['passed'] else '미통과'}.", "",
             "## 1차 지표 · 첫 에피소드 return 차이 (IRG − DR, 실제 40%)", "", cols, "|" + "---:|" * 9, ci_line("main", main_cmp), "",
             "## 실제 40% (72시험)", "", HEAD, SEP] + [arm_row(k, rows) for k in ("irg_wm", "dr_wm")]
    lines += ["", "## 진단 · 실제 100% (고장 회복)", "", HEAD, SEP] + [arm_row(k, rows) for k in ("irg_wm_repaired", "dr_wm_repaired")]
    lines += ["", f"IRG − DR (실제 100%): 평균 {rep['mean']:+.2f}, 구간 [{rep['lo']:+.2f}, {rep['hi']:+.2f}], 낙상 {rep['falls'][0]} / {rep['falls'][1]}."]
    lines += ["", "## 보조 · 제어기 형태 비교 (실제 40%, 판정 안 함)", "",
              "같은 expert에서 만든 두 형태다. 학생 정책 값은 설계 47의 같은 시험이다.", "", HEAD, SEP] + \
             [arm_row(k, both) for k in ("irg_wm", "irg5", "dr_wm", "dr_student")]
    lines += ["", f"IRG world model + MPPI − IRG-v5 학생: 평균 {form_irg['mean']:+.2f}, 구간 [{form_irg['lo']:+.2f}, {form_irg['hi']:+.2f}]."]
    (a.out / "paired.json").write_text(json.dumps(dict(primary=main_cmp, repaired=rep, form_irg=form_irg), indent=2) + "\n")
    with open(a.out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "initial"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
