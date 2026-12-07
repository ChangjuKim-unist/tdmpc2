"""Verify Go1 experiment 39 trial pairing, settings and the prespecified diagnostic branch."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import yaml


CAPS = (0.3, 0.4)
ARMS = ("estimated", "oracle")
NAMES = {"expert": "PPO expert", "prior_only": "기존 증류 정책", "default": "기존 MPPI",
         "prior_init": "정책 평균으로 초기화한 MPPI", "student_only": "별도 행동 복제 정책",
         "student_planner": "행동 복제 정책을 prior로 쓴 MPPI"}
FIELDS = ("first_ticks", "first_return", "first_controlled_ticks", "first_controlled_return", "first_controlled_ended",
          "active_falls", "total_falls", "active_seconds", "active_return", "displacement_m")


def metrics(rows):
    falls = sum(r["active_falls"] for r in rows)
    return dict(falls=falls, rate=60*falls/sum(r["active_seconds"] for r in rows),
                dx=mean(r["displacement_m"] for r in rows),
                duration=mean(r["first_controlled_ticks"] for r in rows)/50,
                reward=mean(r["first_controlled_return"] for r in rows),
                settling=sum(r["total_falls"]-r["active_falls"] for r in rows))


def read_cell(root, reference, block, cap, arm, mode):
    stage = "expert_eval" if mode == "expert" else "planner_eval"
    old = (root.parent / "d37_matched" / arm if arm == "nominal" else
           root.parent / "d38_cross" / f"replay{round(100*cap):03d}" / arm)
    reused = block == 1 and mode in ("default", "expert")
    folder = old if reused else root / f"b{block}/cap0{round(10*cap)}" / arm / mode
    assert (folder / (stage+".ok" if reused else "finished.txt")).stat().st_size
    result = json.loads((folder / (stage+".json")).read_text())
    assert (result["arm"], result["stage"], result["actual_alpha"], result["physics_seed"], result["horizon"], result["ticks"]) == (arm, stage, cap, 3100+block, 25, 1000)
    cfg = yaml.safe_load((old / (stage+".yaml")).read_text())
    cfg["sim"]["motor_strength"] = cap
    cfg["sim"]["seed"] = 3100+block
    cfg["batch"]["seeds"] = list(range(block*100+1, block*100+4))
    cfg["control"]["prior_only"] = mode in ("prior_only", "student_only")
    if mode == "prior_init":
        cfg["control"]["init_mode"] = "prior"
    if mode in ("student_only", "student_planner"):
        cfg["prior"]["student"] = "d39_student"
    assert yaml.safe_load((folder / (stage+".yaml")).read_text()) == cfg, folder
    rows = result["rows"]
    assert [(r["speed"], r["planner_seed"]) for r in rows] == [(v,s) for v in (0.3,0.6) for s in cfg["batch"]["seeds"]]
    initial = np.array([r["initial"] for r in rows])
    assert initial.shape == (6,37) and np.isfinite(initial).all()
    if block >= 4:
        assert result["reset_variation"] == {
            "pose_range": {"roll": [-0.04,0.04], "pitch": [-0.04,0.04], "yaw": [-0.08,0.08]},
            "velocity_range": {"x": [-0.06,0.06], "y": [-0.06,0.06]}}
    np.testing.assert_allclose(initial, reference.setdefault(block, initial), rtol=0, atol=1e-5)
    for r in rows:
        assert np.isfinite([r[k] for k in FIELDS]).all()
        assert 0 < r["first_controlled_ticks"] <= round(50*r["active_seconds"]) <= 1000
        assert 0 <= r["active_falls"] <= r["total_falls"]
    return rows


def make_table(cells):
    lines = ["| 실제 상한 | 학습 상한 | 제어기 | 시험 수 | 자력 보행 낙상 | 분당 낙상 | 평균 전진 (m) | 첫 자력 보행 (초) | 첫 자력 보행 보상 | 안정화 낙상 |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (cap, arm, mode), rows in cells.items():
        m = metrics(rows)
        train_cap = {"estimated": 30, "oracle": 40, "nominal": 100}[arm]
        lines.append(f"| {cap:.0%} | {train_cap}% | {NAMES[mode]} | {len(rows)} | {m['falls']} | {m['rate']:.2f} | {m['dx']:.2f} | {m['duration']:.2f} | {m['reward']:.2f} | {m['settling']} |")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--branch-only", action="store_true")
    args = p.parse_args()
    root = args.root
    init = {}
    first = {(c,a,m): read_cell(root, init, 1,c,a,m) for c in CAPS for a in ARMS for m in ("expert","prior_only","default")}
    gate = []
    for c in CAPS:
        policy = metrics(first[c,"estimated","prior_only"])
        expert = metrics(first[c,"estimated","expert"])
        gate.append(policy["falls"] == 0 and policy["dx"] >= 0.9 * expert["dx"])
    interventions = ("prior_init",) if all(gate) else ("student_only","student_planner")
    if args.branch_only:
        print("\n".join(make_table(first)))
        print("Interventions:", interventions)
        return
    modes = ("expert","prior_only","default", *interventions)
    fresh = {b: {(c,"estimated",m): read_cell(root,init,b,c,"estimated",m) for c in CAPS for m in modes} for b in (2,3)}
    combined = {k: fresh[2][k]+fresh[3][k] for k in fresh[2]}
    output = []
    for b, cells in ((1,first), *fresh.items()):
        for (c,a,m),rows in cells.items():
            for r in rows:
                output.append(dict(block=b, actual_cap=c, train_cap=0.3 if a=="estimated" else 0.4, mode=m,
                                   source="D38 replay" if b==1 and m in ("expert","default") else "D39",
                                   speed=r["speed"], seed=r["planner_seed"], **{k:r[k] for k in FIELDS}))
    with (root/"trials.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(output)
    lines = ["# Go1 토크 포화에서 정책과 MPPI 분해", "",
             "모든 시험은 평지에서 20초간 수행했다. 목표 속도는 0.3·0.6 m/s다. 초기 안정화 25스텝과 리셋 이동을 제외했다. 분당 낙상의 분모는 실제 제어 시간이다. 첫 자력 보행 보상은 정책이 처음 행동한 스텝부터 해당 에피소드 종료 또는 시험 종료까지의 합이다.", "",
             "## 기존 초기 상태에서 정책 단독 평가", "", *make_table(first), "",
             "PPO expert와 전체 MPPI의 이 표 수치는 설계 38의 보완 평가를 재사용했다. 정책 단독 평가만 새로 실행했다.", "",
             "## 시드 설정을 바꾼 고정 자세 반복", "",
             "평가기의 기본 리셋 범위는 0이다. 세 물리 시드에서 대응 초기 상태가 모두 동일했다. 아래 합계에는 각 제어기의 12회 실행이 포함되며, 독립적인 새 자세 12개에 대한 평가로 해석할 수 없다.", "", *make_table(combined)]
    np.testing.assert_array_equal(init[1], init[2])
    np.testing.assert_array_equal(init[1], init[3])
    for b, cells in fresh.items():
        lines += ["", f"### 물리 시드 {3100+b}", "", *make_table(cells)]
    lines += ["", "각 블록 내 여섯 속도·시드 쌍의 초기 몸체·관절 상태 37개 성분은 조건 간 절대 오차 0.00001 이내였다. 보상과 변위는 시험별 평균이다. 상한별 expert와 세계모델의 학습 가중치는 각각 한 벌이다. 서버 원본은 `gpu1:/mnt/newssd/cjkim/td/d39/go1prior01/`에 있다.", "",
              "[설계 및 분기 기준](../../docs/design39_go1_prior_diagnosis_ko.md) · [시험별 지표](trials.csv)"]
    (root/"tables.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
