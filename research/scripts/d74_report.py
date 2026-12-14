"""Design 74 report: main arm per replicate judged by C1 (12 fault-free logs -> none), C2 (36 fault logs, class), C3 (size:
cap <= 0.35, leg K_p <= 0.25), C4 (no undecided, median ticks <= 300); pass = both replicates pass C1-C4 on 48 logs.
Secondary arms (nominal only, half calibration, mismatched condition, large calibration) and R^2. Next-step rule as registered.
Usage: d74_report.py IDENTIFICATION_JSON OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np


def crit(arm):
    logs = arm["logs"]
    free = [v for k, v in logs.items() if k.startswith("nominal")]
    fault = [v for k, v in logs.items() if not k.startswith("nominal")]
    c = dict(C1=all(v["ok"][0] for v in free), C2=all(v["ok"][1] for v in fault), C3=all(v["ok"][2] for v in fault),
             C4=bool(arm["undecided"] == 0 and arm["median_ticks"] <= 300), complete=len(logs) == 48)
    c["passed"] = all(c.values())
    leg_only = all(v["ok"][0] for v in free) and all(all(v["ok"]) for k, v in logs.items() if k.startswith("cap30"))
    return c, leg_only


def main():
    res, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    f = lambda b: "통과" if b else "미통과"  # noqa: E731
    cs = {rep: crit(res[rep]["arms"]["main"]) for rep in ("A", "B")}
    passed = all(c["passed"] for c, _ in cs.values())
    if passed:
        rule = "1 · 통과 → 실기 보정 절차(설정, 시간, 안전)와 논문 방법 문안을 사용자에게 제안"
    elif not all(c["C1"] for c, _ in cs.values()):
        rule = "2 · C1 미통과 → 보정 설정에 한 다리 K_p 0.5를 더한 설계 하나"
    elif all(lo for _, lo in cs.values()):
        rule = "3 · 다리 고장에서만 미통과 → 보정 설정에 한 다리 K_p 설정을 더한 설계 하나"
    else:
        rule = "4 · 그 밖 → 사용자 보고"
    L = ["# 작은 보정 세트로 맞춘 관절 모델의 식별 (설계 74)", "",
         f"**종합 판정** · {f(passed)}. 다음 단계 규칙: {rule}.", "",
         "## 주 팔 (같은 조건의 보정 세트, 약 7분)", "", "|복제|C1 고장 없음|C2 종류|C3 크기|C4 결정|맞은 수|판정까지 중앙값 / 최대|틀린 로그|",
         "|---|---|---|---|---|---:|---|---|"]
    for rep, (c, _) in cs.items():
        a = res[rep]["arms"]["main"]
        L.append(f"|{rep}|{f(c['C1'])}|{f(c['C2'])}|{f(c['C3'])}|{f(c['C4'])}|{a['correct']}/{a['n']}|{a['median_ticks']:.0f} / {a['max_ticks']}|{a['wrong']}|")
    L += ["", "## 보조 팔 (판정 밖)", "", "|팔|복제 A 맞은 수|복제 B 맞은 수|틀린 로그 (A)|", "|---|---:|---:|---|"]
    names = {"nominal_only": "정상 보행만으로 맞춤", "half": "보정 절반 (3.5분)", "mismatch": "다른 조건의 보정 세트"}
    for k, nm in names.items():
        A, B = res["A"]["arms"][k], res["B"]["arms"][k]
        L.append(f"|{nm}|{A['correct']}/{A['n']}|{B['correct']}/{B['n']}|{A['wrong']}|")
    ref = res["large_reference"]
    L.append(f"|설계 55, 64 큰 보정 (설계 71–73)|{ref['arm']['correct']}/{ref['arm']['n']}|—|{ref['arm']['wrong']}|")
    L += ["", "## 고장 없음 시험 로그에서 한 스텝 R² (관절 중앙값)", "", "|모델|교란 n|교란 없음|", "|---|---:|---:|"]
    for rep in ("A", "B"):
        r = res[rep]["r2"]
        for k, nm in (("main", "주"), ("nominal_only", "정상만"), ("half", "절반")):
            L.append(f"|{rep} {nm}|{r[f'{k}_n']:.2f}|{r[f'{k}_0']:.2f}|")
    L.append(f"|큰 보정|{ref['r2']['n']:.2f}|{ref['r2']['0']:.2f}|")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(passed=passed, rule=rule, criteria={k: c for k, (c, _) in cs.items()},
                                                      arms={rep: {k: {kk: v[kk] for kk in ("correct", "n", "undecided", "median_ticks", "max_ticks", "wrong")}
                                                                  for k, v in res[rep]["arms"].items()} for rep in ("A", "B")},
                                                      r2={rep: res[rep]["r2"] for rep in ("A", "B")}, reference=dict(correct=ref["arm"]["correct"], r2=ref["r2"])),
                                                 indent=1, default=float) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
