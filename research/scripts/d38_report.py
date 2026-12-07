"""Verify the paired Go1 cross-evaluation and tabulate six trials per cell."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from d37_report import PAIRS, STAGES, aggregate


ARMS = {"estimated": 0.3, "oracle": 0.4}


def read_results(root, prior):
    cells = {}
    reference = None
    max_initial_difference = 0.0
    audit = json.loads((prior / "training_audit.json").read_text())
    for arm, train_cap in ARMS.items():
        fingerprints = (root / arm / "checkpoints.sha256").read_text().splitlines()
        expected = audit[arm]["final_ppo_sha256"]
        assert any(line.split()[0] == expected and line.endswith("model_5238.pt") for line in fingerprints)
        for stage in STAGES:
            config_path = Path(arm) / (stage + ".yaml")
            new = yaml.safe_load((root / config_path).read_text())
            old = yaml.safe_load((prior / config_path).read_text())
            assert new["sim"].pop("motor_strength") == 0.3 and old["sim"].pop("motor_strength") == 0.4
            assert new == old, f"other settings changed for {arm}/{stage}"
            for cap, folder in ((0.3, root), (0.4, prior)):
                assert (folder / arm / (stage + ".ok")).read_text().strip()
                result = json.loads((folder / arm / (stage + ".json")).read_text())
                assert (result["arm"], result["stage"], result["actual_alpha"], result["physics_seed"],
                        result["horizon"], result["ticks"]) == (arm, stage, cap, 3101, 25, 1000)
                rows = result["rows"]
                assert [(r["speed"], r["planner_seed"]) for r in rows] == PAIRS
                states = np.array([r["initial"] for r in rows])
                assert states.shape == (6, 37) and np.isfinite(states).all()
                if reference is None:
                    reference = states
                np.testing.assert_allclose(states, reference, rtol=0, atol=1e-5)
                max_initial_difference = max(max_initial_difference, float(np.max(np.abs(states-reference))))
                for r in rows:
                    assert np.isfinite([r["first_return"], r["displacement_m"]]).all()
                    assert 0 < r["active_seconds"] <= 20 and 0 < r["first_ticks"] <= 1000
                    assert 0 <= r["active_falls"] <= r.get("total_falls", r["active_falls"])
                cells[cap, train_cap, stage] = rows
    return cells, max_initial_difference


def replay_report(root, cells):
    lines = ["", "## 추가 측정한 첫 자력 보행", "",
             "안정화 단계에서 끝난 에피소드를 건너뛰고, 정책 명령을 처음 적용한 스텝부터 첫 종료 또는 20초 시험 종료까지 보상과 시간을 합산했다. ‘안정화 낙상’은 20초 전체에서 정책이 제어하기 전에 발생한 낙상이다. 재생 결과는 독립 시험 수에 더하지 않았다.", "",
             "| 실제 상한 | 학습 상한 | 제어기 | 첫 자력 보행 보상 | 첫 자력 보행 시간 (s) | 시험 종료로 관찰이 잘린 횟수 | 자력 보행 낙상 | 안정화 낙상 | 평균 전진 변위 (m) |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    detail = []
    matched = 0
    max_diff = dict(first_return=0., active_falls=0., active_seconds=0., displacement_m=0.)
    for cap in (0.3, 0.4):
        replay = root / f"replay{round(100*cap):03d}"
        original = root if cap == 0.3 else root.parent / "d37_matched"
        assert (replay / "finished.txt").read_text().strip()
        for arm, train_cap in ARMS.items():
            assert (root / arm / "checkpoints.sha256").read_bytes() == (replay / arm / "checkpoints.sha256").read_bytes()
            for stage, controller in STAGES.items():
                cfg = Path(arm) / (stage + ".yaml")
                assert yaml.safe_load((replay / cfg).read_text()) == yaml.safe_load((original / cfg).read_text())
                result = json.loads((replay / arm / (stage + ".json")).read_text())
                assert (result["actual_alpha"], result["arm"], result["stage"], result["ticks"]) == (cap, arm, stage, 1000)
                rows = result["rows"]
                assert [(r["speed"], r["planner_seed"]) for r in rows] == PAIRS
                for r, o in zip(rows, cells[cap, train_cap, stage]):
                    np.testing.assert_allclose(r["initial"], o["initial"], rtol=0, atol=1e-5)
                    differences = {k: abs(r[k]-o[k]) for k in max_diff}
                    for k, delta in differences.items():
                        max_diff[k] = max(max_diff[k], delta)
                    matched += int(all(d < 1e-5 for d in differences.values()) and o["first_ticks"] == r["first_ticks"])
                    assert 0 < r["first_controlled_ticks"] <= round(50*r["active_seconds"])
                    assert r["active_falls"] <= r["total_falls"] and np.isfinite([r["first_controlled_return"], r["active_return"]]).all()
                    detail.append(dict(test_cap=cap, train_cap=train_cap, controller=controller,
                                       **{k: v for k, v in r.items() if k != "initial"}))
                reward = np.mean([r["first_controlled_return"] for r in rows])
                seconds = np.mean([r["first_controlled_ticks"] for r in rows]) / 50
                survived = sum(r["first_controlled_ticks"] > 0 and not r["first_controlled_ended"] for r in rows)
                settling = sum(r["total_falls"] - r["active_falls"] for r in rows)
                _, falls, _, dx = aggregate(rows)
                lines.append(f"| {cap:.0%} | {train_cap:.0%} | {controller} | {reward:.2f} | {seconds:.2f} | {survived} | {falls} | {settling} | {dx:.2f} |")
    with (root / "replay_trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(detail)
    lines += ["", f"48쌍 중 {matched}쌍은 원래 시험과 재생의 첫 에피소드 길이가 같고 보상·자력 보행 중 낙상·자력 보행 시간·전진 변위의 절대차가 각각 0.00001 미만이었다. "
              f"최대 절대차는 보상 {max_diff['first_return']:.4g}, 낙상 {max_diff['active_falls']:.0f}회, "
              f"제어 시간 {max_diff['active_seconds']:.4g}초, 변위 {max_diff['displacement_m']:.4g} m였다.",
              "", "[추가 측정 설계](../../docs/design38_go1_controlled_return_ko.md) · [재생 시험별 결과](replay_trials.csv)"]
    original_falls = [sum(r["active_falls"] for r in cells[0.3, train, "planner_eval"]) for train in ARMS.values()]
    replay_falls = [sum(r["active_falls"] for r in detail if r["test_cap"] == 0.3 and
                        r["train_cap"] == train and r["controller"] == "MPPI") for train in ARMS.values()]
    if (original_falls[0] - original_falls[1]) * (replay_falls[0] - replay_falls[1]) < 0:
        lines += ["", f"실제 30%에서 30%·40% 학습 플래너의 자력 보행 낙상은 원래 {original_falls[0]}·{original_falls[1]}회, "
                  f"동일 시드 재생에서는 {replay_falls[0]}·{replay_falls[1]}회로 순서가 바뀌었다. 이 지표로 두 플래너의 순위를 확정하기 어렵다."]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prior = args.root.parent / "d37_matched"
    cells, initial_difference = read_results(args.root, prior)
    fields = ["test_cap", "train_cap", "controller", "speed", "planner_seed", "first_return",
              "first_ticks", "active_falls", "active_seconds", "displacement_m", "total_falls"]
    with (args.root / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for (cap, train_cap, stage), rows in cells.items():
            for row in rows:
                writer.writerow(dict(test_cap=cap, train_cap=train_cap, controller=STAGES[stage],
                                     **{k: row.get(k) for k in fields[3:]}))
    planner = cells[0.3, 0.3, "planner_eval"]
    expert = cells[0.3, 0.3, "expert_eval"]
    more_falls = sum(p["active_falls"] > e["active_falls"] for p, e in zip(planner, expert))
    less_progress = sum(p["displacement_m"] < e["displacement_m"] for p, e in zip(planner, expert))
    lines = ["# Go1 토크 상한 교차 평가", "",
             f"학습과 평가 상한을 모두 30%로 맞췄을 때 MPPI가 같은 조건의 PPO expert보다 자력 보행 중 더 많이 넘어진 시험은 {more_falls}/6개, 전진 변위가 작은 시험은 {less_progress}/6개였다.", "",
             "실제 상한 30%에서 24개 시험을 새로 실행했다. 실제 상한 40%의 24개 시험은 설계 37의 동일 체크포인트 평가에서 가져왔다. 각 행은 두 목표 속도(0.3·0.6 m/s)에서 세 초기 상태씩 20초간 평가한 결과다. 첫 에피소드 누적 보상은 첫 종료 또는 20초까지, 낙상과 전진 변위는 20초 전체에서 리셋 이동과 안정화 구간을 제외해 집계했다. 분당 낙상은 총 낙상을 총 자력 보행 시간으로 나눈 값이다.", "",
             "| 실제 상한 | 학습 상한 | 제어기 | 평균 보상 | 총 낙상 | 분당 낙상 | 평균 전진 변위 (m) |",
             "|---:|---:|---|---:|---:|---:|---:|"]
    for cap in (0.3, 0.4):
        for train_cap in (0.3, 0.4):
            for stage, controller in STAGES.items():
                ret, falls, rate, dx = aggregate(cells[cap, train_cap, stage])
                lines.append(f"| {cap:.0%} | {train_cap:.0%} | {controller} | {ret:.2f} | {falls} | {rate:.2f} | {dx:.2f} |")
    for cap in (0.3, 0.4):
        rows = [row for (actual, _, _stage), group in cells.items() if cap == actual for row in group]
        early = [r["first_ticks"] for r in rows if r["first_ticks"] <= 25]
        note = f" 모두 {early[0]}스텝에서 끝났다." if early and min(early) == max(early) else ""
        lines += ["", f"실제 {cap:.0%}에서 첫 에피소드가 25스텝 안정화 구간 안에 종료된 시험은 {len(early)}/24개였다." + note]
    lines += ["", "## 실제 상한 30%에서의 속도별 보행", "",
              "| 목표 속도 (m/s) | 학습 상한 | 제어기 | 평균 보상 | 총 낙상 | 평균 전진 변위 (m) |",
              "|---:|---:|---|---:|---:|---:|"]
    for speed in (0.3, 0.6):
        for train_cap in (0.3, 0.4):
            for stage, controller in STAGES.items():
                rows = [r for r in cells[0.3, train_cap, stage] if r["speed"] == speed]
                ret, falls, _, dx = aggregate(rows)
                lines.append(f"| {speed} | {train_cap:.0%} | {controller} | {ret:.2f} | {falls} | {dx:.2f} |")
    lines += replay_report(args.root, cells)
    lines += ["", f"여덟 조건에서 대응하는 초기 몸체·관절 상태 37개 성분의 최대 절대차는 {initial_difference:.3g}이었다. "
              "각 제어기의 기존 평가 설정과 새 설정을 파일 단위로 대조했고, 실제 토크 상한만 달랐다. 체크포인트는 학습 상한당 하나이며 전환은 해제했다. 원본 데이터 및 재생 로그는 gpu1의 `/mnt/newssd/cjkim/td/d38/`에 보관했다.",
              "", "[사전 설계](../../docs/design38_go1_cross_eval_ko.md) · [개별 시험 48개](trials.csv) · [실제 상한 40% 원자료](../d37_matched/summary.md)"]
    (args.root / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
