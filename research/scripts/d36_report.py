"""Summarize one completed four-GPU Go1 development pilot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.run
    rows = {}
    for path in root.glob("cap*/summary.json"):
        s = read_json(path)
        key = s["alpha"], s["speed_m_s"]
        if key in rows or s["seed"] != 11 or s["mode"] != "collect":
            raise ValueError(f"Unexpected or duplicate run: {path}")
        if abs(s["active_seconds"] - 150) > 1e-6:
            raise ValueError(f"Exposure differs from protocol: {path}")
        with (path.parent / "baseline.csv").open() as f:
            baseline, = csv.DictReader(f)
        rows[key] = s, baseline
    levels = (1.0, 0.8, 0.6, 0.4)
    speeds = (0.3, 0.6)
    if set(rows) != {(a, v) for a in levels for v in speeds}:
        raise ValueError("expected eight completed runs")
    fits = {a: read_json(root / f"grid{int(round(a*100)):03}/estimate.json") for a in levels}
    lines = ["# Go1 토크 상한 개발 파일럿", "", "개발 시드 11. 각 상한에서 두 속도로 150초씩 자력 보행을 수집했다. "
             "식별기는 에피소드 단위로 분리한 검증 구간을 사용했다. 각 조건의 속도별 손실을 같은 비중으로 평균했다.", "",
             "| 설정 상한 | 훈련 구간 추정 상한 | 검증 손실비 (추정값/정상값) | 낙상 / 자력 보행 5분 |",
             "|---:|---:|---:|---:|"]
    for a in levels:
        fit = fits[a]
        falls = sum(rows[a,v][0]["active_falls"] for v in speeds)
        lines.append(f"| {a:.2f} | {fit['estimated_alpha']:.2f} | {fit['heldout_ratio']:.4f} | {falls} |")
    lines += ["", "## 속도별 미적응 플래너 보행", "",
              "추가 상한 활성 비율의 분모는 자력 보행 중 관절과 물리 스텝의 조합이다. 첫 에피소드의 "
              "전방 변위와 return은 첫 낙상 또는 타임아웃까지 집계했다.", "",
              "| 상한 | 목표 속도 (m/s) | 상한 활성 (%) | 낙상 / 150초 | 첫 에피소드 전방 변위 (m) | 첫 에피소드 return |",
              "|---:|---:|---:|---:|---:|---:|"]
    for a in levels:
        for v in speeds:
            s, b = rows[a,v]
            lines.append(f"| {a:.2f} | {v:.1f} | {100*s['cap_active_joint_fraction']:.2f} | {s['active_falls']} "
                         f"| {float(b['forward_progress']):.2f} | {float(b['first_episode_reward']):.2f} |")
    lines += ["", "## 해석 범위", "", "한 시드에 대한 개발 결과다. 기립 자격, 정상 오수용률, 추정 상한으로 재학습한 제어기의 "
              "성능과 독립 시드에서의 효과는 별도 실험으로 평가한다. 겹치는 예측 창은 독립 반복으로 집계하지 않았다.", "",
              "![후보 상한별 훈련 및 검증 손실](loss_curves.png)", ""]
    plot(fits, root / "loss_curves.png")
    (root / "summary.md").write_text("\n".join(lines))


def plot(fits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), sharex=True)
    for (truth, fit), ax in zip(fits.items(), axes.flat):
        grid = np.array(fit["grid"])
        for field, label in (("pooled_train_loss", "Fit episodes"), ("pooled_heldout_loss", "Held-out episodes")):
            loss = np.array(fit[field])
            ax.plot(grid, loss / loss[-1], label=label)
        ax.axhline(1, color="0.75", linewidth=0.8)
        ax.axvline(truth, color="0.35", linestyle=":", label="Injected limit")
        a = fit["estimated_alpha"]
        ax.scatter([a], [fit["heldout_ratio"]], color="tab:orange", zorder=3, label="Selected on fit episodes")
        ax.set_title(f"Injected limit {truth:.0%}")
        ax.set_ylabel("Loss / nominal loss")
        ax.ticklabel_format(axis="y", useOffset=False)
    for ax in axes[-1]:
        ax.set_xlabel("Candidate torque limit / nominal limit")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
