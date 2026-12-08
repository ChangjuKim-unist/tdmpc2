"""Audit the prespecified Go1 validation branches and paired T1 comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ci(values):
    a=np.asarray(values,np.float64)
    avg=a.mean()
    half=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return (float(avg),float(avg-half),float(avg+half))


def check_states(a,b):
    assert [(r["speed"],r["planner_seed"]) for r in a]==[(r["speed"],r["planner_seed"]) for r in b]
    np.testing.assert_allclose([r["initial"] for r in a],[r["initial"] for r in b],rtol=0,atol=1e-5)


def summarize(rows):
    fall=sum(x["active_falls"] for x in rows)
    sec=sum(x["active_seconds"] for x in rows)
    return dict(first=float(np.mean([x["first_return"] for x in rows])),falls=fall,seconds=sec,rate=60*fall/sec,
                dx=float(np.mean([x["displacement_m"] for x in rows])),
                first_ctrl=float(np.mean([x["first_controlled_return"] for x in rows])),
                settling=sum(x["total_falls"]-x["active_falls"] for x in rows))


def validation(root):
    rows={arm:[] for arm in ("baseline","estimated")}
    validation_rows=[]
    for block in (1,2):
        for arm in rows:
            r=read(root/"validate"/str(block)/arm/"planner_eval.json")
            assert (r["physics_seed"],r["actual_alpha"],r["horizon"],r["ticks"])==(6210+block,.3,25,1000)
            rows[arm].extend(r["rows"])
            validation_rows.extend(dict(block=block,arm=arm,**{k:v for k,v in x.items() if k!="initial"}) for x in r["rows"])
    check_states(rows["baseline"],rows["estimated"])
    ret={arm:summarize(rr)["first"] for arm,rr in rows.items()}
    before=sum(min(a["first_ticks"],b["first_ticks"])<=25 and max(a["first_ticks"],b["first_ticks"])<=25 for a,b in zip(*rows.values()))
    return ret,before,validation_rows


def report(root, estimates):
    ret,before,validation_rows=validation(root)
    save_csv(root/"validation.csv",validation_rows)
    threshold_rows=[]
    planner_seeds=set()
    for i in range(1,21):
        p=root/"calibrate"/str(i)/"nominal"
        c=read(p/"collection.json")
        g=read(p/"estimate.json")
        assert c["physics_seed"]==6500+i and c["cap"]==1 and c["active"]==[1950,1950,1950,1650]*2
        assert not planner_seeds.intersection(c["planner_seeds"])
        planner_seeds.update(c["planner_seeds"])
        assert g["checkpoint_step"]==368920
        threshold_rows.append(dict(log=i,physics_seed=c["physics_seed"],ratio=g["heldout_ratio"],alpha=g["estimated_alpha"]))
    threshold=min(1.,sorted(row["ratio"] for row in threshold_rows)[1])
    save_csv(root/"nominal_calibration.csv",threshold_rows)
    source={}; per_log=[]; trials=[]; stats={}; states=set(); early=[]
    for i in [12,13,14]:
        g=read(estimates/f"id{i}"/"estimate.json")
        full=[]
        for b in g["by_speed"].values():
            tr,he=b["train_windows"],b["heldout_windows"]
            full.append((tr*np.array(b["train_loss"])+he*np.array(b["heldout_loss"]))/(tr+he))
        full=np.mean(full,axis=0)
        alpha=g["grid"][np.flatnonzero(full==full.min())[-1]]
        assert g["estimated_alpha"]==alpha==.3
        admissible = (g["heldout_ratio"]<threshold) and (ret["estimated"]>ret["baseline"])
        source[i] = "switch" if admissible else "fallback"
        arms={}
        train={a:read(root/"train"/str(i)/a/"training.json") for a in ["ft","mixed"]}
        assert train["ft"]["input_hashes"]==train["mixed"]["input_hashes"][:2]
        assert train["ft"]["per_source_batch"]==16 and train["mixed"]["per_source_batch"]==8
        for a in train.values():
            assert (a["trainable"],a["update_steps"],a["base_step"])==(["dynamics"],500,368920)
        for arm in ("ft","nominal","fallback","switch","ungated"):
            r=read(root/"eval"/str(i)/arm/"planner_eval.json")
            assert (r["physics_seed"],r["actual_alpha"],r["ticks"],r["horizon"])==(6300+i,.4,1000,25)
            assert len(r["rows"])==6
            proto=r["protocol"]
            assert proto["method"]==arm and proto["log_id"]==i
            if arm in ("fallback","switch"):
                assert proto["consensus_audit"]["candidates"]>400 and proto["consensus_audit"]["max_abs_score_error"]<.005
                assert proto["dynamics"]["mixed"]==train["mixed"]["saved_sha256"]
            elif arm=="ft":
                assert proto["dynamics"]["ft"]==train["ft"]["saved_sha256"]
            arms[arm]=r["rows"]
            check_states(arms["ft"],r["rows"])
            if arm=="switch":
                gate=proto["switch"]
                np.testing.assert_array_equal(gate["active"], np.rint(np.array([x["active_seconds"] for x in r["rows"]])/.02))
                assert np.all(np.asarray(gate["selected"])<=gate["eligible"])
            trials.extend(dict(log=i,method=arm,**{k:v for k,v in x.items() if k!="initial"}) for x in r["rows"])
        for x in arms["ft"]:
            states.add(tuple(np.round(x["initial"][3:9],6)))
        for sw,fb in zip(arms["switch"],arms["fallback"]):
            # Steps 0..24 settle; the 78th active observation can start switching at tick 102 (zero based).
            if max(sw["first_ticks"],fb["first_ticks"]) <= 102:
                early.append(abs(sw["first_return"]-fb["first_return"]))
        arms["IRG"]=arms[source[i]]
        for arm in arms:
            stats[i,arm]=summarize(arms[arm])
        per_log.append(dict(log=i,ratio=g["heldout_ratio"],full_fit=alpha,branch=source[i],active=sum(gate["active"]),
                            eligible=sum(gate["eligible"]),selected=sum(gate["selected"]),changes=sum(gate["changes"]),
                            **{a:stats[i,a]["first"] for a in arms}))
    assert len(states)==18 and len(trials)==90
    save_csv(root/"trials.csv",trials)
    save_csv(root/"log_results.csv",per_log)
    names={"ft":"latent dynamics fine-tuning","fallback":"consensus fallback","nominal":"정상 재학습 MPPI","IRG":"제출 IRG"}
    paired=[]
    for arm in ["ft","fallback","nominal"]:
        diff=[stats[i,"IRG"]["first"]-stats[i,arm]["first"] for i in source]
        avg,low,high=ci(diff)
        paired.append(dict(baseline=arm,log12=diff[0],log13=diff[1],log14=diff[2],mean=avg,lower95=low,upper95=high))
    save_csv(root/"paired.csv",paired)
    metrics=[]
    for i in source:
        for arm in ("IRG","ft","fallback","nominal","switch","ungated"):
            metrics.append(dict(log=i,method=arm,**stats[i,arm]))
    save_csv(root/"metrics.csv",metrics)
    offline=[]
    for i in (0,12,13,14):
        r=read(root/"replay"/str(i)/"guard"/"guard.json")
        assert r["log_id"]==i and r["estimated_cap"]==.3
        for speed,v in r["results"].items():
            assert v["stream_checks"]>=100 and v["horizon_padding_max_error"]<1e-5
            offline.append(dict(log=i,speed=speed,**v))
    save_csv(root/"guard_replay.csv",offline)
    lines=["# Go1 토크 포화에서 제출 IRG의 개발 검증","",
           "추정 상한 30%에서 원래 SimDist 재학습 MPPI를 검증하고, 실제 상한 40%의 새 시작 상태에서 세 비교군과 평가했다. 각 고장 로그에 0.3·0.6 m/s 각각 3개 상태를 배정했다. 평가 시간은 20초, 제어 주기는 20 ms, MPPI 지평은 25스텝이다. DAgger 정책은 이 비교에 사용하지 않았다.","",
           "## 수용과 전환","",
           f"- 새 정상 로그 20개에서 얻은 수용 임계값은 **{threshold:.6f}**였다. 정상 로그별 속도당 150초의 자력 보행을 수집했다. 이 20개는 임계값을 정하는 자료다.",
           f"- 보정 시뮬레이터의 12쌍에서 첫 에피소드 평균 return은 미적응 {ret['baseline']:.3f}, 추정값 재학습 {ret['estimated']:.3f}였다. 제어를 시작하기 전에 양쪽 모두 종료된 쌍은 {before}개다. 사전 기준은 두 평균의 엄격한 대소 비교다.","",
           "|고장 로그|검증 손실비|정식 실행 경로|창 충족 / 자력 보행|재학습 선택 / 자력 보행|재학습 선택 / 창 충족|","|---:|---:|---|---:|---:|---:|"]
    for row in per_log:
        n=row["active"]; e=row["eligible"]; s=row["selected"]
        lines.append(f"|{row['log']}|{row['ratio']:.4f}|{row['branch']}|{e/n:.1%}|{s/n:.1%}|{s/max(e,1):.1%}|")
    lines+=["","전환 비율은 수용을 가정한 switch 실행에서 측정했다. 정식 IRG에 사용할 경로를 수용 결과에 따라 결정했다. 매 리셋 후 완료된 3스텝 예측 창 50개가 모일 때까지 fallback을 집행했다.","",
            "## 1차 지표 · 첫 에피소드 return","",
            "|IRG − 비교군|로그 12|로그 13|로그 14|로그 평균 차이|95% paired t 구간|","|---|---:|---:|---:|---:|---:|"]
    for row in paired:
        lines.append(f"|{names[row['baseline']]}|{row['log12']:+.2f}|{row['log13']:+.2f}|{row['log14']:+.2f}|{row['mean']:+.2f}|[{row['lower95']:+.2f}, {row['upper95']:+.2f}]|")
    lines+=["","## 고정 시간 보행","",
            "|제어기|평균 첫 return|자력 보행 낙상|분당 낙상|평균 전진 거리 (m)|안정화 낙상|","|---|---:|---:|---:|---:|---:|"]
    for arm in names:
        vs=[stats[i,arm] for i in source]
        f=sum(x["falls"] for x in vs)
        sec=sum(x["seconds"] for x in vs)
        lines.append(f"|{names[arm]}|{np.mean([x['first'] for x in vs]):.2f}|{f}|{60*f/sec:.2f}|{np.mean([x['dx'] for x in vs]):.2f}|{sum(x['settling'] for x in vs)}|")
    lines.extend(["","## 사후 진단 · 추정 상한에서 재학습한 MPPI 단독 실행","",
                  "1차 시험을 본 뒤 18개 시작 상태를 동일하게 재생했다. 각 행은 로그별 6회 평균 첫 return과 자력 보행 낙상 합계다.","",
                  "|로그|재학습 단독 return|전환 return|fallback return|재학습 단독 낙상|전환 낙상|fallback 낙상|",
                  "|---:|---:|---:|---:|---:|---:|---:|"])
    for i in source:
        u,sw,fb=[stats[i,a] for a in ("ungated","switch","fallback")]
        lines.append(f"|{i}|{u['first']:.2f}|{sw['first']:.2f}|{fb['first']:.2f}|{u['falls']}|{sw['falls']}|{fb['falls']}|")
    if all(stats[i,"switch"]["first"]<stats[i,"fallback"]["first"] for i in source):
        lines.extend(["","세 로그에서 수용 후 전환 경로의 평균 첫 return이 각각 단독 fallback보다 낮았다. 동일 로그를 기각하면 두 경로가 같아진다. 따라서 이 자료에서 수용 임계값만 바꿔서는 fallback에 대한 평균 return 우월성을 얻을 수 없다."])
    if early:
        lines.extend(["",f"18개 시작 상태 중 {len(early)}쌍은 switch·fallback 모두 첫 전환 가능 시점 전에 첫 에피소드가 끝났다. 이 쌍에서 첫 return 차이의 절댓값 최댓값은 {max(early):.4f}였다."])
    npos=sum(r["lower95"]>0 for r in paired)
    lines+=["",f"세 비교에서 95% 구간의 하한이 0을 넘은 경우는 **{npos}/3**이다. 구간의 독립 단위는 고장 로그이며 표본 수는 3이다. 초기 상태 18개를 정책 간 짝지었다. 로그는 이전에 확보한 개발 자료이고 정책 재학습의 초기화는 한 벌이다. 새로운 고장 로그의 확인 시험 및 실기 자격 판정과 구분한다.","",
            "각 고장 로그에서 fine-tuning과 consensus의 미세조정 모델이 동일한 고장 원자료를 사용했는지 파일 해시로 검증했다. Consensus는 후보별 두 점수의 모델별 평균을 뺀 후 최솟값을 취했다. 실행 시 실제 첫 계획 반복의 한 로봇에 대해 전체 후보를 별도로 다시 채점했다. Guard의 인과적 재생도 별도로 검사했다.","",
            "[개별 시험](trials.csv) · [로그별 수용과 전환](log_results.csv) · [정상 보정](nominal_calibration.csv) · [전환 신호 재생](guard_replay.csv) · [체크포인트 검증](validation.csv)",""]
    selected_logs=sum(source[i]=="switch" for i in source)
    falls={a:sum(stats[i,a]["falls"] for i in source) for a in ("IRG","fallback","ungated")}
    offline_rates=[]
    for i in (0,12,13,14):
        rr=[v for v in offline if v["log"]==i]
        offline_rates.append(sum(v["selected_ticks"] for v in rr)/sum(v["active_ticks"] for v in rr))
    opening=[f"**1차 결과** · 세 우월성 비교 중 {npos}개에서 로그 단위 95% 구간의 하한이 0을 넘었다. "
             f"고장 로그 3개 중 {selected_logs}개에서 실제 전환 경로를 사용했다. "
             f"18회 시험의 자력 보행 낙상은 정식 IRG {falls['IRG']}회, fallback {falls['fallback']}회, "
             f"재학습 단독 {falls['ungated']}회였다.", "",
             f"기존 미적응 플래너의 보행을 고정해 guard를 재생했을 때, 정상 로그의 자력 보행 시간 중 {offline_rates[0]:.1%}, "
             f"고장 로그에서는 {min(offline_rates[1:]):.1%}–{max(offline_rates[1:]):.1%}에서 재학습 제어기를 선택했다. "
             "이 수치는 전환 신호의 반응을 보여준다. 실제 제어기를 바꾼 효과는 아래 폐루프 비교에서 측정했다.",""]
    lines[2:2]=opening
    (root/"summary.md").write_text("\n".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("estimates",type=Path)
    a=p.parse_args()
    report(a.root,a.estimates)
