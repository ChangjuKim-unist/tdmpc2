"""Design 43 report: apply the registered criteria to the paired Go1 evaluations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

LOGS = (12, 13, 14)
COMPARATORS = ("ft", "fallback", "nominal_student", "nominal_mppi")
DIAGNOSTICS = ("ungated", "perbout", "oracle_student")
NAMES = {"irg2": "IRG-v2", "ft": "FT MPPI", "fallback": "consensus fallback", "nominal_student": "정상 재학습 학생",
         "nominal_mppi": "정상 재학습 MPPI", "ungated": "guard 없는 추정 학생", "perbout": "리셋마다 비우는 guard",
         "oracle_student": "참값 40% 학생"}
T_975_DF2 = 4.302652729911275


def load(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    # Retrained-controller check in the calibrated simulator (true cap 30%).
    base = [r for b in (1, 2) for r in load(a.root / f"validate/b{b}/baseline/planner_eval.json")["rows"]]
    valid, vrows = {}, []
    for log in LOGS:
        stud = [r for b in (1, 2) for r in load(a.root / f"validate/b{b}/student{log}/planner_eval.json")["rows"]]
        for x, y in zip(base, stud):
            assert x["initial"] == y["initial"] and x["planner_seed"] == y["planner_seed"]
        s, u = np.mean([r["first_controlled_return"] for r in stud]), np.mean([r["first_controlled_return"] for r in base])
        valid[log] = bool(s > u)
        vrows.append(dict(log=log, student=s, unadapted=u, passed=valid[log],
                          student_falls=sum(r["active_falls"] for r in stud), unadapted_falls=sum(r["active_falls"] for r in base)))
    trials, quality, guard = [], {}, {}
    data = {}
    for log in LOGS:
        for arm in ("irg2",) + COMPARATORS + DIAGNOSTICS:
            d = load(a.root / f"eval/{log}/{arm}/planner_eval.json")
            data[log, arm] = d
            q = d["protocol"]["quality"]
            for i, r in enumerate(d["rows"]):
                trials.append(dict(log=log, arm=arm, speed=r["speed"], planner_seed=r["planner_seed"],
                                   first_return=r["first_return"], first_controlled_return=r["first_controlled_return"],
                                   active_falls=r["active_falls"], active_seconds=r["active_seconds"],
                                   displacement_m=r["displacement_m"], action_change=q["action_change"][i],
                                   torque_abs=q["torque_abs"][i], torque_at_cap=q["torque_at_cap"][i],
                                   roll_pitch_rate_rms=q["roll_pitch_rate_rms"][i], walking_steps=q["steps"][i]))
            if "guard" in d["protocol"]:
                g = d["protocol"]["guard"]
                guard[log, arm] = dict(selected=sum(g["selected"]) / max(sum(g["active"]), 1), changes=sum(g["changes"]),
                                       warm=[w["initial_sum"] for w in g.get("warm_start", [])])
        for arm in ("irg2",) + COMPARATORS + DIAGNOSTICS:
            assert [r["initial"] for r in data[log, arm]["rows"]] == [r["initial"] for r in data[log, "irg2"]["rows"]], (log, arm)
    with (a.out / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trials[0]))
        w.writeheader(); w.writerows(trials)

    def rows(log, arm):
        if arm == "irg2" and not valid[log]:
            arm = "fallback"  # registered: a log whose student fails the check executes the fallback
        return [t for t in trials if t["log"] == log and t["arm"] == arm]

    def mean_ret(log, arm):
        return float(np.mean([t["first_return"] for t in rows(log, arm)]))

    def falls(arm):
        return sum(t["active_falls"] for log in LOGS for t in rows(log, arm))

    paired, passes = [], []
    for comp in COMPARATORS:
        diff = np.array([mean_ret(log, "irg2") - mean_ret(log, comp) for log in LOGS])
        half = T_975_DF2 * diff.std(ddof=1) / np.sqrt(len(diff))
        lo, hi = diff.mean() - half, diff.mean() + half
        ok = bool(lo > 0 and falls("irg2") <= falls(comp))
        passes.append(ok)
        paired.append(dict(comparator=comp, d12=diff[0], d13=diff[1], d14=diff[2], mean=diff.mean(), lo=lo, hi=hi,
                           irg2_falls=falls("irg2"), comparator_falls=falls(comp), passed=ok))
    with (a.out / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0]))
        w.writeheader(); w.writerows(paired)
    with (a.out / "validation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vrows[0]))
        w.writeheader(); w.writerows(vrows)

    def summary(arm):
        ts = [t for log in LOGS for t in rows(log, arm)]
        sec = sum(t["active_seconds"] for t in ts)
        wsum = sum(t["walking_steps"] for t in ts)
        wavg = lambda k: sum(t[k] * t["walking_steps"] for t in ts) / max(wsum, 1)
        return dict(ret=np.mean([t["first_return"] for t in ts]), falls=sum(t["active_falls"] for t in ts),
                    per_min=60 * sum(t["active_falls"] for t in ts) / sec, disp=np.mean([t["displacement_m"] for t in ts]),
                    dact=wavg("action_change"), tau=wavg("torque_abs"), cap=100 * wavg("torque_at_cap"), rate=wavg("roll_pitch_rate_rms"))
    L = ["# Go1 IRG-v2 개발 검증 (설계 43)", "",
         f"**판정** · 네 비교 중 {sum(passes)}개 통과. 개발 기준은 {'통과' if all(passes) else '미통과'}.", "",
         "실제 토크 상한 40%, 로그 12·13·14, 로그당 0.3·0.6 m/s × 3개 시작 상태, 20초. 모든 팔이 같은 시작 상태와 플래너 시드를 쓴다.", "",
         "## 재학습 확인 (보정 시뮬레이터, 실제 30%)", "",
         "첫 자력 보행 구간 return의 12시험 평균. 학생이 미적응 MPPI보다 커야 통과.", "",
         "|로그|학생|미적응 MPPI|통과|학생 낙상|미적응 낙상|", "|---:|---:|---:|---|---:|---:|"]
    L += [f"|{v['log']}|{v['student']:.2f}|{v['unadapted']:.2f}|{'예' if v['passed'] else '아니오'}|{v['student_falls']}|{v['unadapted_falls']}|" for v in vrows]
    L += ["", "## 1차 지표 · 첫 에피소드 return 차이 (IRG-v2 − 비교군)", "",
          "로그별 6시험 평균의 차이. 구간은 로그 단위 95% paired t(자유도 2). 통과는 하한 > 0이고 IRG-v2 낙상 합이 비교군 이하.", "",
          "|비교군|로그 12|로그 13|로그 14|평균|95% 구간|낙상 IRG-v2 / 비교군|통과|", "|---|---:|---:|---:|---:|---:|---:|---|"]
    L += [f"|{NAMES[r['comparator']]}|{r['d12']:+.2f}|{r['d13']:+.2f}|{r['d14']:+.2f}|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['irg2_falls']} / {r['comparator_falls']}|{'예' if r['passed'] else '아니오'}|" for r in paired]
    L += ["", "## 보행과 동작 품질 (18시험)", "",
          "부드러움은 연속 행동 변화 크기, 노력은 관절 토크 절댓값 평균(N·m), 상한 도달은 상한에 닿은 관절 토크 비율, 흔들림은 몸통 roll·pitch 각속도 RMS(rad/s). 모두 자력 보행 중 평균.", "",
          "|제어기|첫 return|자력 보행 낙상|분당 낙상|평균 전진 (m)|행동 변화|토크|상한 도달 (%)|흔들림|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("irg2",) + COMPARATORS + DIAGNOSTICS:
        s = summary(arm)
        L.append(f"|{NAMES[arm]}|{s['ret']:.2f}|{s['falls']}|{s['per_min']:.2f}|{s['disp']:.2f}|{s['dact']:.3f}|{s['tau']:.2f}|{s['cap']:.1f}|{s['rate']:.3f}|")
    L += ["", "아래 세 줄(guard 없는 학생, 리셋마다 비우는 guard, 참값 학생)은 진단이며 판정에 쓰지 않는다.", "",
          "## Guard", "", "|로그|팔|재학습 선택 / 자력 보행|전환 횟수|초기 50창 합 (0.3, 0.6 m/s)|", "|---:|---|---:|---:|---|"]
    for (log, arm), g in sorted(guard.items()):
        L.append(f"|{log}|{NAMES[arm]}|{100*g['selected']:.1f}%|{g['changes']}|{', '.join(f'{x:+.4f}' for x in g['warm']) or '-'}|")
    L += ["", "[개별 시험](trials.csv) · [비교](paired.csv) · [재학습 확인](validation.csv)", ""]
    (a.out / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
