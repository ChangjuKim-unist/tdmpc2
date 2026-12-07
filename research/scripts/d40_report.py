"""Check that start perturbations actually differed and evaluate fixed Go1 controllers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from d39_report import CAPS, FIELDS, make_table, metrics, read_cell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    audit = json.loads((root.parent/"d37_matched/training_audit.json").read_text())
    for arm, evidence in audit.items():
        files = (root/f"{arm}-input.sha256").read_text().splitlines()
        assert any(line.split()[0] == evidence["final_ppo_sha256"] and line.endswith("model_5238.pt") for line in files)
        fit = (root.parent/"d39_prior/b1/cap03/estimated/fit" if arm=="estimated" else root/"b4/cap04"/arm/"fit")
        config_file = fit/"fit_config.json"
        cfg = json.loads(config_file.read_text())
        fingerprints = (fit/"student.sha256").read_text().splitlines()
        assert any(line.split() == [hashlib.sha256(config_file.read_bytes()).hexdigest(), "config.json"] for line in fingerprints)
        assert (cfg["steps"],cfg["H"],cfg["T"],cfg["hidden"]) == (4000,25,25,[1024,1024,512])
        assert cfg["dataset"] == (root.parent/"d37_matched"/arm/"dataset.txt").read_text().strip()
    keys = [(c,"estimated",m) for c in CAPS for m in ("expert","prior_only","student_only")]
    keys += [(0.4,"estimated","default"),(0.4,"estimated","student_planner"),
             (0.4,"nominal","student_only"),(0.4,"oracle","student_only")]
    reference = {}
    groups = {b:{k:read_cell(root,reference,b,*k) for k in keys} for b in (4,5)}
    # Root quaternion and horizontal velocity distinguish poses independently of the scene origins.
    orientation_velocity = np.concatenate([reference[b][:,3:9] for b in groups])
    assert np.unique(orientation_velocity.round(5),axis=0).shape[0] == 12
    assert np.max(np.abs(orientation_velocity[:,4:])) <= 0.06001
    assert np.allclose(np.linalg.norm(orientation_velocity[:,:4],axis=-1),1.)
    np.savetxt(root/"initial_states.csv", np.column_stack((np.repeat((3104,3105),6),
               np.tile(np.repeat((0.3,0.6),3),2), np.concatenate([np.tile(np.arange(b*100+1,b*100+4),2) for b in groups]),
               orientation_velocity)), delimiter=",", header="physics_seed,speed,planner_seed,qw,qx,qy,qz,vx,vy",comments="",fmt="%.9g")
    all_rows = {k:groups[4][k]+groups[5][k] for k in keys}
    lines = ["# 초기 자세를 바꾼 Go1 검증", "",
             "각 조합은 목표 속도 0.3·0.6 m/s, 물리 시드 3104·3105, 속도·시드 블록당 초기 상태 세 개에서 각 20초간 수행했다. 같은 시험의 37개 초기 상태 성분을 제어기 사이에서 확인했다(절대 오차 0.00001 이내). 환경의 배치 좌표를 제외하고도 실제 시작 자세·수평 속도 조합이 12개로 달랐다. 안정화 중의 낙상은 자력 보행 낙상과 별도로 집계했다.", "",
             "## 두 블록을 합친 결과", "", *make_table(all_rows)]
    for b, g in groups.items():
        lines += ["",f"## 물리 시드 {3100+b}", "",*make_table(g)]
    lines += ["", "## 사전에 지정한 방향 비교", "",
              "각 물리 시드에서 새 방법 − 대조군의 차이다. 분당 낙상 차이가 음수이고 평균 전진 변위 차이가 양수이면 그 블록에서 두 지표가 함께 개선됐다.", "",
              "| 실제 상한 | 비교 | 3104 분당 낙상 차이 | 3104 변위 차이 (m) | 3105 분당 낙상 차이 | 3105 변위 차이 (m) |",
              "|---:|---|---:|---:|---:|---:|"]
    pairs = [(cap,"행동 복제 단독 − 기존 정책 단독",("estimated","student_only"),("estimated","prior_only")) for cap in CAPS]
    pairs += [(0.4,"행동 복제 prior MPPI − 기존 MPPI",("estimated","student_planner"),("estimated","default")),
              (0.4,"추정값 행동 복제 − 정상 행동 복제",("estimated","student_only"),("nominal","student_only")),
              (0.4,"참값 행동 복제 − 정상 행동 복제",("oracle","student_only"),("nominal","student_only"))]
    for c,label,method,comparator in pairs:
        diff=[]
        for b,g in groups.items():
            a=metrics(g[(c,*method)])
            z=metrics(g[(c,*comparator)])
            diff.extend((a["rate"]-z["rate"],a["dx"]-z["dx"]))
        lines.append(f"| {c:.0%} | {label} | " + " | ".join(f"{x:+.2f}" for x in diff)+" |")
    out=[]
    for b, g in groups.items():
        for (cap,arm,mode),rows in g.items():
            for r in rows:
                out.append(dict(block=b,test_cap=cap, train_cap={"estimated":0.3,"oracle":0.4,"nominal":1.0}[arm],
                                mode=mode,speed=r["speed"],seed=r["planner_seed"],**{k:r[k] for k in FIELDS}))
    with (root/"trials.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    lines += ["", "세 행동 복제 정책은 학습 상한별로 저장된 각 PPO expert 데이터에서 동일한 학습 코드·시드·예산으로 얻었다. 결과는 고정된 정책당 12개 시작 상태에서의 개발 비교이며, 학습 시드 간 분산을 추정하지 않는다. 서버 원본은 `gpu1:/mnt/newssd/cjkim/td/d40/go1starts01/`에 있다.",
              "", "[설계](../../docs/design40_go1_varied_starts_ko.md) · [시험별 결과](trials.csv) · [초기 자세와 속도](initial_states.csv)"]
    (root/"tables.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
