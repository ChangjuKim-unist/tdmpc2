"""Check paired Go1 trials and aggregate first-episode return and fixed-time walking outcomes."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


ARMS = {"baseline": "미적응", "nominal": "정상값 100%", "oracle": "참값 40%", "estimated": "추정값 30%"}
STAGES = {"planner_eval": "MPPI", "expert_eval": "PPO expert"}
PAIRS = list(product([0.3, 0.6], [101, 102, 103]))


def read_trials(root):
    trials, initial = [], None
    for stage, arm in product(STAGES, ARMS):
        result = json.loads((root / arm / f"{stage}.json").read_text())
        assert (result["arm"], result["stage"], result["physics_seed"], result["actual_alpha"],
                result["horizon"], result["ticks"]) == (arm, stage, 3101, 0.4, 25, 1000)
        rows = result["rows"]
        assert [(r["speed"], r["planner_seed"]) for r in rows] == PAIRS
        states = np.array([r["initial"] for r in rows])
        assert states.shape == (6, 37) and np.isfinite(states).all()
        if initial is None:
            initial = states
        np.testing.assert_allclose(states, initial, rtol=0, atol=1e-5)
        for r in rows:
            assert 0 < r["first_ticks"] <= 1000 and 0 < r["active_seconds"] <= 20 and r["active_falls"] >= 0
            assert np.isfinite([r["first_return"], r["active_seconds"], r["displacement_m"]]).all()
            trials.append(dict(stage=stage, arm=arm, **{k: v for k, v in r.items() if k != "initial"}))
    return trials


def aggregate(rows):
    falls = sum(r["active_falls"] for r in rows)
    seconds = sum(r["active_seconds"] for r in rows)
    return (np.mean([r["first_return"] for r in rows]), falls, 60 * falls / seconds,
            np.mean([r["displacement_m"] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    trials = read_trials(root)
    with (root / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trials[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)
    lines = ["# Go1 토크 상한 40%에서의 재학습 파일럿", "",
             "같은 평지에서 모든 제어기에 정상 토크의 40%를 적용했다. 목표 속도는 0.3·0.6 m/s이며, 제어기별로 각 속도의 세 초기 상태에서 20초씩 평가했다. 같은 속도·시드 쌍의 초기 몸체 상태·관절 위치·속도는 모든 제어기에서 절대 허용오차 0.00001 이내로 일치했다. 전환은 해제했다.", "",
             "## 폐루프 평가", "",
             "보상은 첫 종료 또는 20초까지의 누적 보상이다. 낙상과 변위는 재시작을 포함한 20초 전체에서 집계했고, 리셋 순간의 좌표 이동과 리셋 후 0.5초의 안정화 구간은 제외했다. 낙상률은 낙상 합계를 실제 제어 시간 합계로 나눴고, 변위는 전방을 양으로 한 시험당 평균이다.", "",
             "| 제어기 | 재학습 상한 | 평균 보상 | 총 낙상 | 분당 낙상 | 평균 전방 변위 (m) |",
             "|---|---|---:|---:|---:|---:|"]
    for (stage, controller), (arm, name) in product(STAGES.items(), ARMS.items()):
        rows = [r for r in trials if (r["arm"], r["stage"]) == (arm, stage)]
        reward, falls, rate, dx = aggregate(rows)
        lines.append(f"| {controller} | {name} | {reward:.2f} | {falls} | {rate:.2f} | {dx:.2f} |")
    by_arm = {arm: [r for r in trials if r["stage"] == "planner_eval" and r["arm"] == arm] for arm in ARMS}
    wins = sum(x["first_return"] > y["first_return"] for x, y in zip(by_arm["oracle"], by_arm["estimated"]))
    worse = sum(x["active_falls"] > y["active_falls"] for x, y in zip(by_arm["estimated"], by_arm["baseline"]))
    lines += ["", f"참값 플래너의 첫 에피소드 보상이 추정값 플래너보다 높은 초기 상태는 {wins}/6개였다. "
              f"추정값 플래너의 고정 시간 낙상이 미적응 플래너보다 많은 초기 상태는 {worse}/6개였다."]
    lines += ["", "## 목표 속도별 MPPI 결과", "",
              "| 목표 속도 (m/s) | 재학습 상한 | 평균 보상 | 미적응 대비 보상 차이 | 정상 재학습 대비 보상 차이 | 총 낙상 | 평균 전방 변위 (m) |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for speed in (0.3, 0.6):
        rows = [r for r in trials if r["stage"] == "planner_eval" and r["speed"] == speed]
        by_arm = {arm: aggregate([r for r in rows if r["arm"] == arm]) for arm in ARMS}
        for arm, (reward, falls, _, dx) in by_arm.items():
            lines.append(f"| {speed} | {ARMS[arm]} | {reward:.2f} | {reward-by_arm['baseline'][0]:+.2f} | "
                         f"{reward-by_arm['nominal'][0]:+.2f} | {falls} | {dx:.2f} |")
    lines += ["", "## 동결 모델 식별 반복", "",
              "실제 상한은 40%다. 두 속도에서 자력 보행을 각각 150초 수집했다. 훈련 에피소드로 후보를 선택하고, 분리한 검증 에피소드에서 정상값 대비 예측 손실비를 구했다. 30%는 탐색 격자의 하한이다.", "",
              "| 개발 시드 | 추정 상한 | 추정값 검증 손실비 | 참값 검증 손실비 |",
              "|---:|---:|---:|---:|"]
    for seed in (11, 12, 13, 14):
        path = root / f"id{seed}" / "estimate.json" if seed != 11 else root.parent / "d36_dev11/grid040/estimate.json"
        fit = json.loads(path.read_text())
        assert fit["checkpoint_step"] == 368920
        grid, held = fit["grid"], fit["pooled_heldout_loss"]
        np.testing.assert_allclose(grid, np.arange(30, 101, 5) / 100)
        np.testing.assert_allclose(fit["heldout_ratio"], held[grid.index(fit["estimated_alpha"])] / held[-1])
        if seed != 11:
            for speed in (0.3, 0.6):
                meta = json.loads((path.parent / f"s0{int(10*speed)}" / "summary.json").read_text())
                assert (meta["seed"], meta["alpha"], meta["speed_m_s"]) == (seed, 0.4, speed)
                np.testing.assert_allclose(meta["active_seconds"], 150.0)
        for s in fit["by_speed"].values():
            assert set(s["train_episodes"]).isdisjoint(s["heldout_episodes"])
            assert min(s["train_windows"], s["heldout_windows"]) > 0
        lines.append(f"| {seed} | {fit['estimated_alpha']:.0%} | {fit['heldout_ratio']:.4f} | {held[grid.index(0.4)]/held[-1]:.4f} |")
    lines += ["", "## 학습 예산 확인", "",
              "세 조건 모두 같은 PPO 가중치에서 737,280 전이를 학습한 뒤, 최종 expert로 각각 65,536 전이를 수집했다. SimDist의 동역학·보상·가치·정책을 공통 체크포인트에서 1,000회 업데이트했다. 수집량이 같아도 낙상으로 에피소드 길이가 달라지면 이력과 예측 구간을 모두 포함하는 학습 창의 수는 달라질 수 있다.", "",
              "| 재학습 상한 | 수집 전이 | 에피소드 | 유효 학습 창 후보 |",
              "|---|---:|---:|---:|"]
    for arm in ("nominal", "oracle", "estimated"):
        for stage in ("train", "export", "record", "process", "distill", "expert_eval", "planner_eval"):
            assert (root / arm / (stage + ".ok")).read_text().strip()
        dataset = (root / arm / "dataset.txt").read_text().strip()
        metrics = json.loads((root / arm / "datasets/sim" / dataset /
                              "processed_data_go1_H-25_T-25/dataset_metrics.json").read_text())
        n = metrics["num_episodes"]
        transitions = round(n * metrics["avg_episode_length"])
        assert transitions == 32 * 2048
        lines.append(f"| {ARMS[arm]} | {transitions:,} | {n} | {metrics['num_trajectories']:,} |")
    lines += ["", "재학습 상한 30%는 시드 11로 미리 고정했다. 추가 식별 시드는 독립적인 로그 수집 반복이다. 재학습 초기화는 조건마다 하나이고, 세 평가 시드는 동일 학습 정책을 반복 측정한다. 본 파일럿은 한 고장 강도와 평지만 다룬다.", "",
              "모델과 원본 로그를 저장한 서버 경로는 `gpu1:/mnt/newssd/cjkim/td/d37/pilot01/`이다.",
              "[사전 실험 설계](../../docs/design37_go1_matched_retraining_ko.md) · [개별 시험 결과](trials.csv) · [학습 체크포인트 및 토크 검증](training_audit.json)"]
    (root / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
