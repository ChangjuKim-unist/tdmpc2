"""Design 93 report: end-to-end at true cap 0.33 (design-87 sessions, design-90 short-log sizes) with an improved retraining.
V: reference P (true-size U(0.31, 0.35) 3-seed ensemble PFX_t_ens3) falls <= 25 (n), <= 5 (0). K2: every session's 4-seed ensemble
non-inferior to P (d89_report.noninf). Reported, not judged: single references vs the design-87 ones (effect of the change), K2 without
sessions whose range misses the true cap, the design 79-88 return rule, settling falls.
Usage: d93_report.py RUN PFX OUT gate|full   (mounts /d87, /pilot for the old students)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402
from d91_report import settling  # noqa: E402

CAP = "0.33"
SESSIONS = dict(n1=0.34, n2=0.24, n3=0.33, o1=0.31, o2=0.30, o3=0.30)  # design-90 short c, replicate A


def speeds(x):
    return " / ".join(str(sum(r["falls"] for r in x if r["speed"] == s)) for s in (0.3, 0.6))


def main():
    run, pfx, out, mode = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    P = {c: R.rows_of(run, CAP, f"{pfx}_t_ens3", f"{c}_s0") for c in "n0"}
    old = {c: R.rows_of(Path("/pilot"), CAP, "d87_t_ens3", f"{c}_s0") for c in "n0"}
    f = {c: R.falls(P[c]) for c in "n0"}
    V = f["n"] <= 25 and f["0"] <= 5
    L = [f"## V · 기준 P의 보행 가능성 (참 크기 U(0.31, 0.35) seed 1–3 앙상블, 실제 상한 {CAP})", "",
         "|조건|P 낙상 (0.3 / 0.6 m/s)|안정화|한도|P 첫 return|이전 재학습 앙상블 낙상|P − 이전 return [95%]|", "|---|---:|---:|---:|---:|---:|---:|"]
    for c, lim in (("n", 25), ("0", 5)):
        p = R.paired(P[c], old[c])
        L.append(f"|{c}|{f[c]} ({speeds(P[c])})|{settling(run, CAP, f'{pfx}_t_ens3', c)}|{lim}|{np.mean([r['ret'] for r in P[c]]):.2f}|"
                 f"{R.falls(old[c])} ({speeds(old[c])})|{p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]|")
    new1, old1 = [], []
    for k in (1, 2, 3):
        new1.append(R.falls(R.rows_of(run, CAP, f"{pfx}_t_p{k}", "n")))
        old1.append(R.falls(R.rows_of(Path("/d87"), CAP, f"d87_t_p{k}", "n")))
    L += ["", f"참 크기 학생 하나씩, 교란 낙상 (PPO seed 1 2 3): {' '.join(map(str, new1))} (이전 {' '.join(map(str, old1))})", "", f"V · {'만족' if V else '불만족'}"]
    if mode == "gate":
        (out / "gate.json").write_text(json.dumps(dict(V=V, falls_P=f, singles_n=new1), indent=1) + "\n")
        print("\n".join(L)); print("GATE_PASS" if V else "GATE_FAIL")
        return
    L += ["", f"## 시험 (실제 상한 {CAP}, 72시험) · 4개 앙상블 대 P", "",
          "|세션|짧은 c|범위|실제 값 포함|앙상블 낙상 (안정화)|P 낙상|return − P [95%]|한쪽 95% 하한 (허용)|K2|이전 규칙|", "|---|---:|---|---|---:|---:|---:|---:|---|---|"]
    K2, K2cov, res, Q = True, True, {}, {}
    for key, c in SESSIONS.items():
        cond, lo = ("n" if key[0] == "n" else "0"), round(c - 0.02, 2)
        pre, cov = f"{pfx}_k{round(lo * 100):03d}", lo - 1e-9 <= float(CAP) <= lo + 0.10 + 1e-9
        x = R.rows_of(run, CAP, f"{pre}_ens", f"{cond}_s0")
        r, o = N.noninf(x, P[cond]), R.like_true(x, P[cond])
        K2 &= r["ok"]
        K2cov &= r["ok"] or not cov
        Q[(pre, cond)] = x
        res[f"{cond}{key[1]}"] = dict(r, c=c, covered=bool(cov), old_ok=o["ok"])
        L.append(f"|{cond}{key[1]}|{c:.2f}|U({lo:.2f}, {lo + 0.10:.2f})|{'예' if cov else '아니오'}|{R.falls(x)} ({settling(run, CAP, pre + '_ens', cond)})|{r['falls'][1]}|"
                 f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['lb1']:+.2f} (−{r['ret_margin']:.2f})|{'만족' if r['ok'] else '불만족'}|{'만족' if o['ok'] else '불만족'}|")
    L += ["", f"K2 · {'만족' if K2 else '불만족'} (범위가 실제 값을 포함하는 세션만 보면 {'만족' if K2cov else '불만족'}, 판정 안 함)", "", "## 동작 품질 (72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += [R.quality(f"P · {c}", P[c]) for c in "n0"] + [R.quality(f"이전 앙상블 · {c}", old[c]) for c in "n0"]
    L += [R.quality(f"{p}_ens · {c}", x) for (p, c), x in sorted(Q.items())]
    passed = bool(V and K2)
    L[:0] = [f"# 상한 {CAP} 끝까지 확인 ({pfx})", "", f"**종합 판정** · {'통과' if passed else '미통과'} (V {'만족' if V else '불만족'}, K2 {'만족' if K2 else '불만족'}).", ""]
    res.update(passed=passed, V=V, K2=K2, K2_covered=K2cov, falls_P=f, singles_n=new1)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
