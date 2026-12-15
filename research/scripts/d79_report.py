"""Design 79 report: retraining tolerance to the identified cap size. Students alone at actual cap 0.37 (judged) and 0.43
(secondary, not judged), with the design-66 nuisances (n) and without (0). Per arm and condition: falls while walking
(72 trials), first-controlled-episode return paired by unit (6 units, 95% paired t), quality statistics.
Rule (registered): X ~ T in a condition iff falls_X <= falls_T + max(5, ceil(0.25 falls_T)) and the 95% upper bound of
return X - T >= 0. R2 = B ~ T in both conditions; R3 = falls_B <= falls_W and the 95% lower bound of B - W > 0 in both.
Pass = R2 and R3. Described with the same rule: E ~ T (R1) and O ~ T. Usage: d79_report.py RUN_ROOT OUT_DIR"""
import json
import math
import sys
from pathlib import Path

import numpy as np

T5 = 2.5706  # t(0.975, 5)
UNITS = range(6)
ARMS = {"d79_e": "E 추정값 U(0.23, 0.27)", "d79_b": "B 오차 폭 U(0.23, 0.40)", "d79_t": "T 참 크기 U(0.35, 0.39)",
        "d79_o": "O 과대 U(0.39, 0.43)", "d67_drn": "W 넓은 DR U(0.30, 1.00)"}
COND = {"n": "교란 있음", "0": "교란 없음"}


def rows_of(root, cap, arm, cond):
    out = []
    for u in UNITS:
        d = json.loads((root / "eval" / cap / str(u) / f"{arm}_{cond}" / "planner_eval.json").read_text())
        assert abs(d["actual_alpha"] - float(cap)) < 1e-9
        q = d["protocol"]["quality"]
        for i, r in enumerate(d["rows"]):
            out.append(dict(unit=u, seed=r["planner_seed"], speed=r["speed"], ret=r["first_controlled_return"],
                            falls=r["active_falls"], secs=r["active_seconds"], dx=r["displacement_m"],
                            dact=q["action_change"][i], tau=q["torque_abs"][i], sat=q["torque_at_cap"][i],
                            rp=q["roll_pitch_rate_rms"][i], initial=r["initial"]))
    return out


def paired(x, y):
    d = []
    for u in UNITS:
        a = [r for r in x if r["unit"] == u]
        b = [r for r in y if r["unit"] == u]
        assert [r["seed"] for r in a] == [r["seed"] for r in b]
        np.testing.assert_allclose([r["initial"] for r in a], [r["initial"] for r in b], atol=1e-5)
        d.append(np.mean([r["ret"] for r in a]) - np.mean([r["ret"] for r in b]))
    d = np.array(d)
    h = T5 * d.std(ddof=1) / math.sqrt(len(d))
    return dict(diff=d.round(3).tolist(), mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h))


def falls(x):
    return int(sum(r["falls"] for r in x))


def like_true(x, t):
    p = paired(x, t)
    margin = max(5, math.ceil(0.25 * falls(t)))
    return dict(p, falls=(falls(x), falls(t)), margin=margin, ok=bool(falls(x) <= falls(t) + margin and p["hi"] >= 0))


def quality(name, x):
    m = lambda k: float(np.mean([r[k] for r in x]))  # noqa: E731
    mins = sum(r["secs"] for r in x) / 60
    return (f"|{name}|{m('ret'):.2f}|{falls(x)}|{falls(x) / mins:.2f}|{m('dx'):.2f}|{m('dact'):.3f}|{m('tau'):.2f}|"
            f"{100 * m('sat'):.1f}|{m('rp'):.3f}|")


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    res, L = {}, ["# 재학습 크기 허용 범위 (설계 79)", ""]
    for cap in ("0.37", "0.43"):
        res[cap] = {}
        for cond in ("n", "0"):
            R = {a: rows_of(root, cap, a, cond) for a in ARMS}
            t, b, w = R["d79_t"], R["d79_b"], R["d67_drn"]
            r = dict(R1=like_true(R["d79_e"], t), R2=like_true(b, t), O=like_true(R["d79_o"], t))
            pw = paired(b, w)
            r["R3"] = dict(pw, falls=(falls(b), falls(w)), ok=bool(falls(b) <= falls(w) and pw["lo"] > 0))
            r["falls"] = {a: falls(x) for a, x in R.items()}
            res[cap][cond] = r
            tag = "판정" if cap == "0.37" else "보조, 판정 안 함"
            L += [f"## 실제 상한 {cap} · {COND[cond]} ({tag})", "",
                  "첫 자력 보행 return 차이(단위 6개 평균, 95% paired t 구간), 자력 보행 낙상(72시험) 앞 / 뒤.", "",
                  "|비교|단위별 차이|평균|95% 구간|낙상|기준|", "|---|---|---:|---:|---:|---|"]
            for k, lab in (("R1", "E − T"), ("R2", "B − T"), ("O", "O − T"), ("R3", "B − W")):
                c = r[k]
                L.append(f"|{lab}|{' '.join(f'{v:+.2f}' for v in c['diff'])}|{c['mean']:+.2f}|[{c['lo']:+.2f}, {c['hi']:+.2f}]|"
                         f"{c['falls'][0]} / {c['falls'][1]}|{'만족' if c['ok'] else '불만족'}|")
            L += ["", "|학생|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"] + [quality(ARMS[a], x) for a, x in R.items()] + [""]
    m = res["0.37"]
    R1 = m["n"]["R1"]["ok"] and m["0"]["R1"]["ok"]
    R2 = m["n"]["R2"]["ok"] and m["0"]["R2"]["ok"]
    R3 = m["n"]["R3"]["ok"] and m["0"]["R3"]["ok"]
    passed = R2 and R3
    if passed and R1:
        rule = "1 · 통과, 추정값 재학습도 참 크기와 같음 → 상한 크기 치우침은 재학습에서 문제 아님. 다리 K_p 같은 형식(설계 80) 사용자 보고"
    elif passed:
        rule = "2 · 통과, 추정값 재학습은 참 크기보다 나쁨 → 오차 폭 재학습을 방법에 넣음. 다리 K_p 같은 형식(설계 80) 사용자 보고"
    elif R3:
        rule = "3 · R2 미통과, R3 통과 → 오차 폭이 넓어 손해. 보정 오프셋으로 추정값을 옮기는 설계"
    else:
        rule = "4 · R3 미통과 → 상한 재학습에서 넓은 DR과 차이 없음. 사용자 보고"
    L[1:1] = ["", f"**종합 판정** · {'통과' if passed else '미통과'} (R2 {'만족' if R2 else '불만족'}, R3 {'만족' if R3 else '불만족'}; "
              f"R1 {'만족' if R1 else '불만족'}, 판정 밖). 다음 단계 규칙: {rule}.", ""]
    res.update(passed=passed, R1=R1, R2=R2, R3=R3, rule=rule)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
