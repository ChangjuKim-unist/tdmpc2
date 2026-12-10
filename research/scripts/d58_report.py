"""Design 58 report: students after DAgger rounds 1-6 (labels x4, fit 3000) vs the design-56 true-fault student, under the
design-54 protocol (logs 36-41, FL K_p = 0). Verdict from the registered rule on the round-6 student."""
import argparse
import json
from pathlib import Path

import numpy as np

import d49_report
import d53_report

LOGS = (36, 37, 38, 39, 40, 41)
SEEDS = (71, 72, 73, 74, 75, 76)
ROUNDS = tuple(f"dagger_r{k}" for k in range(1, 7))
NAMES = {**{f"dagger_r{k}": f"설계 58 라운드 {k} 학생" for k in range(1, 7)}, "student_orc1000": "설계 56 참 고장 학생",
         "teacher_orc1000": "참 고장 선생 1000", "nominal_mppi": "정상 재학습 MPPI"}


def renamed(rows, arm):
    for r in rows:
        r["arm"] = arm
    return rows


def collection(run):
    """Per-round labelling diagnostics: student falls per env and teacher-student action RMSE (round 1 is shared)."""
    out = {}
    for k in range(1, 7):
        drivers = ["shared"] if k == 1 else [str(s) for s in SEEDS]
        ds = [json.loads((run / "teacher_orc/dagger/collect/dagger" / f"r{k}" / d / "collection.json").read_text()) for d in drivers]
        out[k] = dict(falls_per_env=float(np.mean([np.mean(d["falls"]) for d in ds])),
                      ticks=float(np.mean([d["total_ticks"] for d in ds])),
                      rmse=float(np.mean([d["teacher_driver_rmse"] for d in ds])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "raw57", "raw56", "raw54", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d53_report.LOGS = LOGS
    d49_report.NAMES.update(NAMES)
    rows = [r for arm in ROUNDS for r in d53_report.rows_of(a.raw, arm)]
    rows += renamed(d53_report.rows_of(a.raw56, "oracle_student"), "student_orc1000")
    rows += d53_report.rows_of(a.raw57, "teacher_orc1000")
    rows += d53_report.rows_of(a.raw54, "nominal_mppi")
    falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in NAMES}
    old, mppi, r6 = falls["student_orc1000"], falls["nominal_mppi"], falls["dagger_r6"]
    pair = d53_report.paired("dagger_r6", "student_orc1000", rows, "first_controlled_return")
    if r6 <= mppi and pair["lo"] > 0:
        verdict = "성공"
    elif r6 < old:
        verdict = "부분"
    else:
        verdict = "실패"
    drop = falls["dagger_r6"] < 0.9 * falls["dagger_r5"]
    lines = ["# Go1 다리 하나 마비: 증류 늘리기 (설계 58)", "",
             f"**판정 규칙 결과** · {verdict}. 라운드 6 학생 낙상 {r6}, 설계 56 학생 {old}, 정상 MPPI {mppi}.",
             f"라운드 5 → 6 평가 낙상 10% 넘게 감소: {'예' if drop else '아니오'} ({falls['dagger_r5']} → {r6}).", "",
             "## 라운드별 평가 낙상 (72시험 합)", "", "|라운드|낙상|", "|---|---:|"]
    lines += [f"|{k}|{falls[f'dagger_r{k}']}|" for k in range(1, 7)]
    lines += ["", f"비교: 설계 56 학생(2라운드, 라벨 1배) {old}, 정상 MPPI {mppi}, 참 고장 선생 {falls['teacher_orc1000']}.", "",
              "## 라운드 6 학생 − 설계 56 학생 (로그별 첫 자력 보행 return 차이)", "", "|평균|95% 구간|", "|---:|---:|",
              f"|{pair['mean']:+.2f}|[{pair['lo']:+.2f}, {pair['hi']:+.2f}]|"]
    diag = None
    try:
        diag = collection(a.raw)
    except FileNotFoundError:
        pass
    if diag:
        lines += ["", "## 라벨 수집 중 진단 (라운드 1은 BC 학생, 공용)", "",
                  "|라운드|환경당 학생 낙상|시뮬레이션 스텝|선생−학생 행동 RMSE|", "|---|---:|---:|---:|"]
        lines += [f"|{k}|{v['falls_per_env']:.1f}|{v['ticks']:.0f}|{v['rmse']:.3f}|" for k, v in diag.items()]
    lines += ["", "## 동작 품질 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in NAMES]
    (a.out / "paired.json").write_text(json.dumps(dict(verdict=verdict, falls=falls, pair=pair, round5_to_6_drop_over_10pct=drop,
                                                       collection=diag), indent=2, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
