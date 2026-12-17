"""Design 94 report: end-to-end at true cap 0.33 on fresh short logs with a floor (0.28) on the retraining range (12 sessions).
V (known from design 93): reference P (true-size U(0.31, 0.35) 3-seed ensemble, 6-round distillation) falls <= 25 (n), <= 5 (0).
K2: every session is decided as a cap fault and its 4-seed ensemble is non-inferior to P (d89_report.noninf). Reported, not judged:
what the range would be without the floor, sessions where the floor acted, sessions whose range misses the true cap, the fixed range
U(0.28, 0.38) without size identification, the design 79-88 return rule, settling falls, falls during the logs.
Usage: d94_report.py RUN OUT"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402
from d91_report import settling  # noqa: E402

CAP = "0.33"


def row(run, pre, cond, P):
    x = R.rows_of(run, CAP, f"{pre}_ens", f"{cond}_s0")
    return x, N.noninf(x, P[cond]), R.like_true(x, P[cond]), settling(run, CAP, f"{pre}_ens", cond)


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((run / "identification.json").read_text())
    pre = {float(l.split()[0]): l.split()[2] for l in (run / "ranges.txt").read_text().splitlines()}
    P = {c: R.rows_of(run, CAP, "d93_t_ens3", f"{c}_s0") for c in "n0"}
    f = {c: R.falls(P[c]) for c in "n0"}
    V = f["n"] <= 25 and f["0"] <= 5
    L = ["## V (설계 93의 시험을 다시 씀)", "", f"P 낙상: 교란 {f['n']} (한도 25), 교란 없음 {f['0']} (한도 5). V {'만족' if V else '불만족'}. 안정화 구간 낙상 "
         f"{settling(run, CAP, 'd93_t_ens3', 'n')}, {settling(run, CAP, 'd93_t_ens3', '0')}.", "",
         "## 세션별 식별과 시험 (실제 상한 0.33, 72시험, 4개 앙상블 대 P)", "",
         "|세션|종류|크기 c (오차)|범위|하한 없는 시작값|실제 값 포함|앙상블 낙상 (안정화)|P 낙상|return − P [95%]|한쪽 95% 하한 (허용)|K2|이전 규칙|",
         "|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---|"]
    K2, K2cov, res, Q = True, True, {}, {}
    for key, s in ident.items():
        a, cond = s["A"], s["cond"]
        if "lo" not in s:
            K2 = False
            res[key] = dict(ok=False, cls=a["cls"])
            L.append(f"|{key}|{a['cls']}|{a['c']:.2f} ({a['err']:+.2f})|–|–|–|–|{f[cond]}|–|–|불만족 (종류)|–|")
            continue
        p = pre[s["lo"]]
        x, r, o, st = row(run, p, cond, P)
        K2 &= r["ok"]
        K2cov &= r["ok"] or not a["covered"]
        Q[(p, cond)] = x
        res[key] = dict(r, c=a["c"], lo=s["lo"], lo_nofloor=a["lo_nofloor"], covered=a["covered"], old_ok=o["ok"], prefix=p)
        L.append(f"|{key}|{a['cls']}|{a['c']:.2f} ({a['err']:+.2f})|U({s['lo']:.2f}, {s['lo'] + 0.10:.2f})|{a['lo_nofloor']:.2f}{' *' if a['lo_nofloor'] < s['lo'] - 1e-6 else ''}|"
                 f"{'예' if a['covered'] else '아니오'}|{R.falls(x)} ({st})|{r['falls'][1]}|{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|"
                 f"{r['lb1']:+.2f} (−{r['ret_margin']:.2f})|{'만족' if r['ok'] else '불만족'}|{'만족' if o['ok'] else '불만족'}|")
    L += ["", "* 하한 0.28이 작동한 세션.", "", f"K2 · {'만족' if K2 else '불만족'} (범위가 실제 값을 포함하는 세션만 보면 {'만족' if K2cov else '불만족'}, 판정 안 함)", "",
          "|세션당 평균|교란|교란 없음|", "|---|---:|---:|"]
    m = lambda g: "|".join(f"{np.mean([g(s) for s in ident.values() if s['cond'] == c]):.1f}" for c in "n0")  # noqa: E731
    L += [f"|로그에서 걷다가 넘어진 횟수|{m(lambda s: s['falls_ident'] + s['falls_offset'])}|", f"|로그의 안정화 구간 낙상|{m(lambda s: s['settling'])}|",
          f"|걷는 시간 (초)|{m(lambda s: s['walk_s'])}|"]
    L += ["", "## 크기 식별 없이 늘 U(0.28, 0.38)로 재학습했다면 (판정 안 함)", "", "|조건|낙상|P 낙상|return − P [95%]|K2 조건|", "|---|---:|---:|---:|---|"]
    for c in "n0":
        x, r, o, st = row(run, pre[0.28], c, P)
        Q[(pre[0.28], c)] = x
        res[f"fixed_{c}"] = r
        L.append(f"|{c}|{R.falls(x)}|{r['falls'][1]}|{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|{'만족' if r['ok'] else '불만족'}|")
    L += ["", "## 동작 품질 (72시험)", "", "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += [R.quality(f"P · {c}", P[c]) for c in "n0"] + [R.quality(f"{p}_ens · {c}", x) for (p, c), x in sorted(Q.items())]
    passed = bool(V and K2)
    L[:0] = ["# 상한 0.33, 새 짧은 로그와 범위 하한 0.28 (설계 94)", "", f"**종합 판정** · {'통과' if passed else '미통과'} (V {'만족' if V else '불만족'}, K2 {'만족' if K2 else '불만족'}).", ""]
    res.update(passed=passed, V=V, K2=bool(K2), K2_covered=bool(K2cov), falls_P=f)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
