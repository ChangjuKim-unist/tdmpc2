"""Design 45 report: IRG-v3 (design 44) against the domain-randomized student on the same trials."""
import argparse
import json
from pathlib import Path

import numpy as np

LOGS = (15, 16, 17)
T_975_DF2 = 4.302652729911275


def rows(path):
    return json.loads(Path(path).read_text())["rows"]


def quality(path):
    q = json.loads(Path(path).read_text())["protocol"]["quality"]
    w = np.array(q["steps"], float)
    return {k: float((np.array(q[k]) * w).sum() / max(w.sum(), 1)) for k in ("action_change", "torque_abs", "torque_at_cap", "roll_pitch_rate_rms")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d44", type=Path)
    p.add_argument("d45", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    accepted = {log: json.loads((a.d44/f"id{log}/estimate.json").read_text())["heldout_ratio"] < 1.0 for log in LOGS}

    def arm_rows(log, arm):
        if arm == "irg3":
            return rows(a.d44/f"eval/{log}/{'irg3' if accepted[log] else 'fallback'}/planner_eval.json")
        if arm in ("irg3_repaired", "ungated_repaired", "ungated"):
            return rows(a.d44/f"eval/{log}/{arm}/planner_eval.json")
        name = "expert_eval.json" if arm == "dr_teacher" else "planner_eval.json"
        return rows(a.d45/f"eval/{log}/{arm}/{name}")

    for log in LOGS:
        ref = [r["initial"] for r in arm_rows(log, "irg3")]
        for arm in ("dr_student", "dr_teacher"):
            assert [r["initial"] for r in arm_rows(log, arm)] == ref, (log, arm)
        assert [r["initial"] for r in arm_rows(log, "dr_student_repaired")] == [r["initial"] for r in arm_rows(log, "irg3_repaired")]
    mean = lambda log, arm: float(np.mean([r["first_return"] for r in arm_rows(log, arm)]))
    falls = lambda arm: sum(r["active_falls"] for log in LOGS for r in arm_rows(log, arm))
    diff = np.array([mean(log, "irg3") - mean(log, "dr_student") for log in LOGS])
    half = T_975_DF2 * diff.std(ddof=1) / np.sqrt(3)
    lo, hi = diff.mean() - half, diff.mean() + half
    passed = bool(lo > 0 and falls("irg3") <= falls("dr_student"))
    L = ["# Go1 DR 비교군 (설계 45)", "", f"**판정** · IRG-v3 − DR 학생: {'통과' if passed else '미통과'}.", "",
         "실제 상한 40%, 설계 44와 같은 18개 시작 상태와 플래너 시드. DR 학생은 상한 U(0.3, 1.0)에서 같은 예산(PPO 240회, 행동 복제, DAgger 2라운드)으로 학습했다.", "",
         "## 1차 지표 · 첫 에피소드 return 차이 (IRG-v3 − DR 학생)", "",
         "|로그 15|로그 16|로그 17|평균|95% 구간|낙상 IRG-v3 / DR|", "|---:|---:|---:|---:|---:|---:|",
         f"|{diff[0]:+.2f}|{diff[1]:+.2f}|{diff[2]:+.2f}|{diff.mean():+.2f}|[{lo:+.2f}, {hi:+.2f}]|{falls('irg3')} / {falls('dr_student')}|", ""]

    def line(name, arm, paths):
        rs = [r for log in LOGS for r in arm_rows(log, arm)]
        qs = [quality(pth(log)) for log in LOGS for pth in [paths]]
        q = {k: np.mean([x[k] for x in qs]) for k in qs[0]}
        sec = sum(r["active_seconds"] for r in rs)
        return (f"|{name}|{np.mean([r['first_return'] for r in rs]):.2f}|{sum(r['active_falls'] for r in rs)}|"
                f"{60*sum(r['active_falls'] for r in rs)/sec:.2f}|{np.mean([r['displacement_m'] for r in rs]):.2f}|"
                f"{q['action_change']:.3f}|{q['torque_abs']:.2f}|{100*q['torque_at_cap']:.1f}|{q['roll_pitch_rate_rms']:.3f}|")
    head = ["|제어기|첫 return|자력 보행 낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += ["## 실제 40% (18시험)", ""] + head + [
        line("IRG-v3", "irg3", lambda log: a.d44/f"eval/{log}/irg3/planner_eval.json"),
        line("DR 학생", "dr_student", lambda log: a.d45/f"eval/{log}/dr_student/planner_eval.json"),
        line("guard 없는 추정 학생", "ungated", lambda log: a.d44/f"eval/{log}/ungated/planner_eval.json"),
        line("DR 교사 (PPO, 진단)", "dr_teacher", lambda log: a.d45/f"eval/{log}/dr_teacher/expert_eval.json"), ""]
    L += ["## 진단 · 실제 100% (고장 회복)", ""] + head + [
        line("IRG-v3", "irg3_repaired", lambda log: a.d44/f"eval/{log}/irg3_repaired/planner_eval.json"),
        line("추정 학생 단독", "ungated_repaired", lambda log: a.d44/f"eval/{log}/ungated_repaired/planner_eval.json"),
        line("DR 학생", "dr_student_repaired", lambda log: a.d45/f"eval/{log}/dr_student_repaired/planner_eval.json"), ""]
    (a.out/"summary.md").write_text("\n".join(L))
    (a.out/"paired.json").write_text(json.dumps(dict(diff=diff.tolist(), lo=lo, hi=hi, passed=passed,
                                                    falls_irg3=falls("irg3"), falls_dr=falls("dr_student")), indent=2))
    print("\n".join(L))


if __name__ == "__main__":
    main()
