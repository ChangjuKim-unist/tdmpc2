"""Audit data pairing and compute the prespecified Go1 DAgger development comparisons."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import yaml


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def signature(initial):
    return tuple(np.round(np.asarray(initial)[3:9], 6))


def summarize(rows):
    falls = sum(r["active_falls"] for r in rows)
    exposure = sum(r["active_seconds"] for r in rows)
    return dict(n=len(rows), falls=falls, exposure_s=exposure, rate=60*falls/exposure,
                dx=mean(r["displacement_m"] for r in rows),
                first_s=0.02*mean(r["first_controlled_ticks"] for r in rows),
                reward=mean(r["active_return"] for r in rows),
                settling=sum(r["total_falls"]-r["active_falls"] for r in rows))


def report(root):
    arms = ["dagger", "expert"]
    seeds = [71, 72, 73]
    speeds = [0.3, 0.6]
    replay = read(root / "replay/replay.json")
    initial_weights = next(line.split()[0] for line in (root/"initial.sha256").read_text().splitlines() if line.endswith("params.pkl"))
    seen_collect = set()
    collect_states = {}
    hashes = {}
    trained = {}
    for arm in arms:
        for seed in seeds:
            for rnd in (1, 2):
                key = str(seed) if rnd == 2 and arm == "dagger" else "shared"
                directory = Path("collect") / arm / f"r{rnd}" / key
                data = read(root / directory / "collection.json")
                assert data["physics_seed"] == 4100+rnd and data["cap"] == 0.3
                assert data["count"] == [1024]*6 and [p[0] for p in data["pairs"]] == [0.3]*3+[0.6]*3
                assert data["arm"] == arm and data["round"] == rnd and data["iteration"] == 5238
                assert data["student"] == (f"d41_dagger_{seed}_r1" if arm == "dagger" and rnd == 2 else "d39_student")
                assert (data["teacher_driver_rmse"] > 0) == (arm == "dagger")
                if rnd not in collect_states:
                    collect_states[rnd] = data["initial"]
                np.testing.assert_allclose(data["initial"], collect_states[rnd], rtol=0, atol=1e-5)
                seen_collect.update(signature(initial) for initial in data["initial"])
                tr = read(root / "fit" / arm / f"r{rnd}" / str(seed) / "training.json")
                assert (tr["arm"], tr["seed"], tr["round"]) == (arm, seed, rnd)
                assert (tr["steps"], tr["half_batch"], tr["new_labels"], tr["old_windows"]) == (1500, 128, 6144*rnd, replay["windows"])
                parent_hash = initial_weights if rnd == 1 else trained[arm, seed, 1]
                assert tr["parent_sha256"] == parent_hash
                assert len(tr["pool"]) == rnd and str(directory) in tr["pool"]
                for source, sha in tr["pool"].items():
                    assert source.startswith(f"collect/{arm}/")
                    assert sha == hashes.setdefault(source, sha)
                trained[arm, seed, rnd] = tr["params_sha256"]
    assert len(hashes) == 6 and len(set(trained.values())) == 12 and len(seen_collect) == 12
    paired = {}
    grouped = defaultdict(list)
    trials = []
    for b in (1, 2, 3):
        for arm in ["teacher", "initial", *arms]:
            for seed in (seeds if arm in arms else ["shared"]):
                d = root/"eval"/f"b{b}"/arm/str(seed)
                stage = "expert_eval" if arm == "teacher" else "planner_eval"
                result = read(d / (stage + ".json"))
                cfg = yaml.safe_load((d / (stage + ".yaml")).read_text())
                assert cfg["sim"]["motor_strength"] == result["actual_alpha"] == 0.4
                assert cfg["sim"]["seed"] == result["physics_seed"] == 5100+b
                assert result["ticks"] == 1000 and result["horizon"] == 25 and len(result["rows"]) == 6
                assert not cfg["control"]["err_switch"]["enabled"] and not cfg["sim"]["context_oracle"]
                if arm == "teacher":
                    assert cfg["policy"]["iteration"] == 5238 and cfg["prior"]["student"] is None
                else:
                    assert not cfg["policy"]["rl_run"] and cfg["control"]["prior_only"]
                    assert cfg["prior"]["student"] == ("d39_student" if arm == "initial" else f"d41_{arm}_{seed}_r2")
                for i, r in enumerate(result["rows"]):
                    speed = r["speed"]
                    assert speed == speeds[i//3] and r["planner_seed"] == 5000 + 100*b + 1 + i%3
                    initial = r["initial"]
                    reference = paired.setdefault((b,i), initial)
                    np.testing.assert_allclose(initial, reference, rtol=0, atol=1e-5)
                    assert len(initial) == 37 and r["active_falls"] <= r["total_falls"]
                    grouped[arm, seed, speed].append(r)
                    trials.append(dict(block=b, policy=arm, training_seed=seed, **{k:v for k,v in r.items() if k!="initial"}))
    tested = {signature(initial) for initial in paired.values()}
    assert len(tested) == 18 and not seen_collect.intersection(tested) and len(trials) == 144
    stats = {k:summarize(v) for k,v in grouped.items()}
    assert all(v["n"] == 9 for v in stats.values())
    rows = [dict(policy=m, seed=s, speed=v, **val) for (m,s,v),val in stats.items()]
    save_csv(root / "metrics.csv", rows)
    save_csv(root / "trials.csv", trials)
    checks = []
    for speed in speeds:
        for seed in seeds:
            a = stats["dagger", seed, speed]
            for base in ["expert", "initial"]:
                ref = stats[base, seed if base=="expert" else "shared", speed]
                assert ref["dx"] > 0
                checks.append(dict(speed=speed,seed=seed,baseline=base,rate_change=a["rate"]-ref["rate"],
                                   distance_ratio=a["dx"]/ref["dx"],passes=a["rate"] < ref["rate"] and a["dx"] >= .95*ref["dx"]))
    save_csv(root / "decision.csv", checks)
    names = dict(teacher="PPO expert",initial="초기 학생",expert="expert 궤적 추가",dagger="DAgger")
    overview = []
    for speed in speeds:
        dagger_counts = [stats["dagger", seed, speed]["falls"] for seed in seeds]
        control_counts = [stats["expert", seed, speed]["falls"] for seed in seeds]
        base = stats["initial","shared",speed]
        passed = sum(c["passes"] for c in checks if c["baseline"] == "expert" and c["speed"] == speed)
        def counts(values):
            return "·".join(map(str, values))
        overview.append(f"- **{speed} m/s.** 초기 학생은 자력 보행 중 {base['falls']}회 넘어졌다. "
                        f"추가 학습 시드 71·72·73 순서로 DAgger는 {counts(dagger_counts)}회, "
                        f"같은 양의 expert 궤적을 더한 정책은 {counts(control_counts)}회 넘어졌다. "
                        f"두 추가 학습군 사이의 사전 비교를 {passed}/3개 시드가 통과했다.")
    lines = ["# Go1 학생 방문 상태의 expert 지도", "", *overview, "",
             "평지에서 학습 시 토크 상한은 정상의 30%, 평가 시 상한은 40%였다. 속도마다 9개 시작 상태를 모든 정책에 대응시켰다. 총 144회 × 20초이며 서로 다른 평가 시작 상태는 18개다. 3개 학습 시드는 같은 초기 학생의 추가 학습 반복이다.", "",
             "## 속도·추가 학습 시드별 성능", "",
             "|목표 속도 (m/s)|제어기|학습 시드|자력 보행 낙상|자력 보행 시간 합 (s)|분당 낙상|평균 전진 (m)|첫 자력 보행 (s)|안정화 낙상|",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for speed in speeds:
        for arm in ["teacher","initial","expert","dagger"]:
            for seed in seeds if arm in arms else ["shared"]:
                v = stats[arm,seed,speed]
                s = seed if seed != "shared" else "—"
                lines.append(f"|{speed}|{names[arm]}|{s}|{v['falls']}|{v['exposure_s']:.2f}|{v['rate']:.2f}|{v['dx']:.2f}|{v['first_s']:.2f}|{v['settling']}|")
    lines += ["", "분당 낙상은 자력 보행 낙상 합을 해당 보행 시간 합으로 나눈 값이다. 전진 변위는 시험당 평균이며 리셋 순간의 위치 변경을 제외했다. 첫 자력 보행 시간에는 첫 제어 스텝 이전의 안정화가 들어가지 않는다.",
              "", "## 개발 기준 판정", "",
              "각 속도·학습 시드에서 DAgger의 분당 낙상이 더 낮고 평균 전진 변위가 대조군의 95% 이상이어야 한다. 95%는 개발용으로 고정한 허용폭이다.", "",
              "|속도 (m/s)|학습 시드|대조군|분당 낙상 차이|변위 비율|통과|", "|---:|---:|---|---:|---:|---|"]
    for c in checks:
        passed = "예" if c["passes"] else "아니오"
        lines.append(f"|{c['speed']}|{c['seed']}|{names[c['baseline']]}|{c['rate_change']:+.2f}|{100*c['distance_ratio']:.1f}%|{passed}|")
    success = all(c["passes"] for c in checks)
    lines.extend(["", f"전체 개발 판정은 **{'통과' if success else '미통과'}**다. 대조군·초기 학생과의 12개 비교 중 {sum(c['passes'] for c in checks)}개가 두 조건을 충족했다.",
                  "", f"원본 데이터 {replay['steps']:,}스텝의 유효 윈도 {replay['windows']:,}개로 replay를 구성했다. 각 추가 학습군은 회차당 6,144개씩 2회 수집했다. 모든 시드에서 같은 초기 가중치, 회차별 레이블 예산과 업데이트 수, 회차 간 체크포인트 해시 연결을 확인했다. 매 평가 블록에서 37개 초기 상태 성분을 정책 간 절대오차 0.00001 이내로 대조했다. 수집과 평가의 시작 자세·수평 속도 조합은 겹치지 않았다.", ""])
    lines.extend(["각 학생은 배포 시 관절·몸체의 고유감각 이력과 명령만 입력받았다. 이 시험은 같은 PPO expert와 초기 학생에서 출발해 토크 포화 한 조건의 추가 학습 방법을 비교했다. 고장 로그나 사전학습 체크포인트 사이의 변동은 측정하지 않았다. 개별 시험과 시드별 판정은 아래 파일에 담았다.", "",
                  "[144개 개별 시험](trials.csv) · [속도·시드별 집계](metrics.csv) · [사전 조건별 판정](decision.csv)", ""])
    (root / "summary.md").write_text("\n".join(lines))
    print(json.dumps(dict(success=success, comparisons=checks), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
