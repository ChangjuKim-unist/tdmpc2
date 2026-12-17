"""Design 95 report: the design-94 sessions (true cap 0.33, range floor 0.28) with teachers trained for 1000 PPO iterations.
References: P = true-size U(0.31, 0.35) 3-seed ensemble of the same pipeline (d95_t_ens3); P240 = the design-93 one (d93_t_ens3).
V: falls of P <= 25 (n), <= 5 (0). K2: every session's 4-seed ensemble is non-inferior (d89_report.noninf) to P AND to P240.
Mode gate: V and the sessions of the range U(0.28, 0.38) only. Reported, not judged: change against the 240-iteration ensembles of
the same range, the U(0.28, 0.38) teachers alone (old, new), the fixed range, settling falls, the design 79-88 return rule.
Usage: d95_report.py RUN OUT gate|full"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402
from d91_report import settling  # noqa: E402

CAP = "0.33"
YN = lambda b: "만족" if b else "불만족"  # noqa: E731


def main():
    run, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((run / "identification.json").read_text())
    old = {float(l.split()[0]): l.split()[2] for l in (run / "ranges_d94.txt").read_text().splitlines()}
    ev = lambda name, c: R.rows_of(run, CAP, name, f"{c}_s0")  # noqa: E731
    mean = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
    P, P0 = {c: ev("d95_t_ens3", c) for c in "n0"}, {c: ev("d93_t_ens3", c) for c in "n0"}
    f = {c: R.falls(P[c]) for c in "n0"}
    V = f["n"] <= 25 and f["0"] <= 5
    L = ["## V · 참 크기 앙상블 P (U(0.31, 0.35), seed 1–3)", "", "|조건|P 낙상 (안정화)|한도|P return|240회 P 낙상|240회 P return|새 − 240회 return [95%]|", "|---|---:|---:|---:|---:|---:|---:|"]
    for c, lim in (("n", 25), ("0", 5)):
        p = R.paired(P[c], P0[c])
        L.append(f"|{c}|{f[c]} ({settling(run, CAP, 'd95_t_ens3', c)})|{lim}|{mean(P[c]):.2f}|{R.falls(P0[c])}|{mean(P0[c]):.2f}|{p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]|")
    L += ["", f"V · {YN(V)}", "", "## 세션별 시험 (실제 상한 0.33, 72시험, 4개 앙상블)", "",
          "|세션|크기 c (오차)|범위|앙상블 낙상 (안정화)|240회 앙상블 낙상|P 낙상|return − P [95%]|한쪽 95% 하한 (허용)|K2 대 P|return − 240회 P|K2 대 240회 P|이전 규칙 (P)|",
          "|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|"]
    ok, okP, okP0, res, Q = True, True, True, {}, {}
    for key, s in ident.items():
        if mode == "gate" and abs(s["lo"] - 0.28) > 1e-9:
            continue
        a, c, lo = s["A"], s["cond"], s["lo"]
        n = f"d95_k{round(lo * 100):03d}_ens"
        x, y = ev(n, c), ev(old[lo] + "_ens", c)
        r, r0, o = N.noninf(x, P[c]), N.noninf(x, P0[c]), R.like_true(x, P[c])
        okP, okP0, ok = okP and r["ok"], okP0 and r0["ok"], ok and r["ok"] and r0["ok"]
        Q[(lo, c)] = (x, y)
        res[key] = dict(vs_P=r, vs_P240=r0, old_rule=o["ok"], c=a["c"], lo=lo, covered=a["covered"], falls_240=R.falls(y))
        L.append(f"|{key}|{a['c']:.2f} ({a['err']:+.2f})|U({lo:.2f}, {lo + 0.10:.2f}){'' if a['covered'] else ' 놓침'}|{R.falls(x)} ({settling(run, CAP, n, c)})|{R.falls(y)}|{f[c]}|"
                 f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['lb1']:+.2f} (−{r['ret_margin']:.2f})|{YN(r['ok'])}|{r0['mean']:+.2f}|{YN(r0['ok'])}|{YN(o['ok'])}|")
    L += ["", f"K2 · {YN(ok)} (P만 보면 {YN(okP)}, 240회 P만 보면 {YN(okP0)})"]
    for c in "n0":  # the fixed range U(0.28, 0.38) without size identification
        if (0.28, c) not in Q:
            Q[(0.28, c)] = (ev("d95_k028_ens", c), ev(old[0.28] + "_ens", c))
    L += ["", "## 선생 PPO 240 → 1000 iteration의 변화 (범위마다, 판정 안 함)", "", "|범위 · 조건|낙상 240 → 1000|return 240 → 1000|차이 [95%]|행동 변화 240 → 1000|토크 240 → 1000 (N·m)|", "|---|---:|---:|---:|---:|---:|"]
    for (lo, c), (x, y) in sorted(Q.items()):
        p, g = R.paired(x, y), lambda z, k: np.mean([r[k] for r in z])
        L.append(f"|U({lo:.2f}, {lo + 0.10:.2f}) · {c}|{R.falls(y)} → {R.falls(x)}|{mean(y):.2f} → {mean(x):.2f}|{p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]|"
                 f"{g(y, 'dact'):.3f} → {g(x, 'dact'):.3f}|{g(y, 'tau'):.2f} → {g(x, 'tau'):.2f}|")
    L += ["", "## 크기를 재지 않고 늘 U(0.28, 0.38)로 재학습했다면 (판정 안 함)", "", "|조건|낙상|P 낙상|return − P [95%]|K2 조건 (P)|", "|---|---:|---:|---:|---|"]
    for c in "n0":
        x = Q[(0.28, c)][0]
        r = N.noninf(x, P[c])
        L.append(f"|{c}|{R.falls(x)}|{f[c]}|{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|{YN(r['ok'])}|")
    try:
        T = {(k, s): R.rows_of(run, CAP, f"{k}_teacher_p{s}", "n") for k in ("d93", "d95") for s in (1, 2, 3, 4)}
        L += ["", "## U(0.28, 0.38) 선생 혼자, 교란 (판정 안 함)", "", "|PPO seed|낙상 240 → 1000|return 240 → 1000|", "|---|---:|---:|"]
        L += [f"|{s}|{R.falls(T[('d93', s)])} → {R.falls(T[('d95', s)])}|{mean(T[('d93', s)]):.2f} → {mean(T[('d95', s)]):.2f}|" for s in (1, 2, 3, 4)]
        res["teachers"] = {k: [R.falls(T[(k, s)]) for s in (1, 2, 3, 4)] for k in ("d93", "d95")}
    except FileNotFoundError:
        pass
    L += ["", "## 동작 품질 (72시험)", "", "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += [R.quality(f"P · {c}", P[c]) for c in "n0"] + [R.quality(f"U({lo:.2f}, {lo + 0.10:.2f}) · {c}", x) for (lo, c), (x, _) in sorted(Q.items())]
    passed = bool(V and ok)
    head = "1차 관문" if mode == "gate" else "종합 판정"
    L[:0] = ["# 상한 0.33, 선생 PPO 1000 iteration (설계 95)", "", f"**{head}** · {'통과' if passed else '미통과'} (V {YN(V)}, K2 {YN(ok)}{', U(0.28, 0.38) 세션만' if mode == 'gate' else ''}).", ""]
    res.update(mode=mode, passed=passed, V=V, K2=bool(ok), K2_P=bool(okP), K2_P240=bool(okP0), falls_P=f)
    (out / ("gate.json" if mode == "gate" else "paired.json")).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("\n".join(L))
    if mode == "gate":
        print("GATE_PASS" if passed else "GATE_FAIL")


if __name__ == "__main__":
    main()
