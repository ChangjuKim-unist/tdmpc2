"""Design 96 report: one frozen recipe at true caps 0.33, 0.36 and 0.43 from fresh short logs (design-94 range rule, design-93
distillation, 1000 PPO iterations, 4-seed ensemble), tested on fresh evaluation seeds (offset OFF).
P(cap) = true-size U(cap - 0.02, cap + 0.02) 3-seed ensemble of the same recipe. V per cap: falls <= 25 (n), <= 5 (0).
K2: every session is decided as a cap fault and its ensemble is non-inferior to P(cap) (d89_report.noninf).
Reported, not judged: no-size-identification policies (broad U(0.28, 1.00), fixed U(0.28, 0.38); 4 seeds each, same recipe) and the
paired difference of the sessions' ensembles to the broad one, settling falls, falls during the logs, the design 79-88 return rule.
Design 134: D96_CONDS (default "n0") = the conditions of the run (held-out runs have only "n"); V checks the conditions present.
Usage: d96_report.py RUN OUT OFF"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402

CAPS = tuple(os.environ.get("D96_CAPS", "0.33 0.36 0.43").split())  # design 97: D96_CAPS=0.30
CONDS = os.environ.get("D96_CONDS", "") or "n0"  # design 134: D96_CONDS=n for runs without clean-condition sessions
YN = lambda b: "만족" if b else "불만족"  # noqa: E731


def main():
    run, out, off = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    pre = {float(l.split()[0]): l.split()[2] for l in (run / "ranges.txt").read_text().splitlines()}
    refs = dict(l.split() for l in (run / "refs.txt").read_text().splitlines())  # cap -> prefix of the true-size students
    memo = {}

    def ev(cap, name, c):
        if (cap, name, c) not in memo:
            memo[(cap, name, c)] = R.rows_of(run, cap, name, f"{c}_s{off}")
        return memo[(cap, name, c)]

    def settling(cap, name, c):
        return sum(r["total_falls"] - r["active_falls"] for u in R.UNITS for r in
                   json.loads((run / "eval" / cap / str(u) / f"{name}_{c}_s{off}" / "planner_eval.json").read_text())["rows"])

    mean = lambda x: float(np.mean([r["ret"] for r in x]))  # noqa: E731
    L, res, V, K2, Q = [], {}, True, True, []
    L += ["## V · 참 크기 앙상블 P", "", "|상한|P 낙상 교란 (안정화)|P 낙상 교란 없음 (안정화)|P return 교란 / 없음|V|", "|---|---:|---:|---:|---|"]
    P = {(cap, c): ev(cap, f"{refs[cap]}_ens3", c) for cap in CAPS for c in CONDS}
    for cap in CAPS:
        f = {c: R.falls(P[(cap, c)]) for c in CONDS}
        v = f.get("n", 0) <= 25 and f.get("0", 0) <= 5
        V &= v
        res[f"V_{cap}"] = dict(falls=f, ok=bool(v))
        cell = lambda c: f"{f[c]} ({settling(cap, refs[cap] + '_ens3', c)})" if c in CONDS else "–"  # noqa: E731
        rm = lambda c: f"{mean(P[(cap, c)]):.2f}" if c in CONDS else "–"  # noqa: E731
        L.append(f"|{cap}|{cell('n')}|{cell('0')}|{rm('n')} / {rm('0')}|{YN(v)}|")
    adv = []
    for cap in CAPS:
        ident = json.loads((run / f"identification_{cap}.json").read_text())
        L += ["", f"## 실제 상한 {cap} · 세션별 (72시험, 4개 앙상블 대 P)", "",
              "|세션|종류|크기 c (오차)|범위|실제 값 포함|앙상블 낙상 (안정화)|P 낙상|return − P [95%]|한쪽 95% 하한 (허용)|K2|이전 규칙|",
              "|---|---|---:|---|---|---:|---:|---:|---:|---|---|"]
        for key, s in ident.items():
            a, c = s["A"], s["cond"]
            if c not in CONDS:  # design 134: only the run's conditions
                continue
            p = P[(cap, c)]
            if "lo" not in s:
                K2 = False
                res[f"{cap}_{key}"] = dict(ok=False, cls=a["cls"])
                L.append(f"|{key}|{a['cls']}|{a['c']:.2f} ({a['err']:+.2f})|–|–|–|{R.falls(p)}|–|–|불만족 (종류)|–|")
                continue
            lo, n = s["lo"], pre[s["lo"]] + "_ens"
            x = ev(cap, n, c)
            r, o = N.noninf(x, p), R.like_true(x, p)
            b = R.paired(x, ev(cap, pre_broad(run) + "_ens", c))
            adv.append((cap, key, c, b, R.falls(x), R.falls(ev(cap, pre_broad(run) + "_ens", c))))
            K2 &= r["ok"]
            Q.append((cap, n, c))
            res[f"{cap}_{key}"] = dict(r, c=a["c"], lo=lo, lo_nofloor=a["lo_nofloor"], covered=a["covered"], old_ok=o["ok"])
            L.append(f"|{key}|{a['cls']}|{a['c']:.2f} ({a['err']:+.2f})|U({lo:.2f}, {lo + 0.10:.2f}){' *' if a['lo_nofloor'] < lo - 1e-6 else ''}|{'예' if a['covered'] else '아니오'}|"
                     f"{R.falls(x)} ({settling(cap, n, c)})|{r['falls'][1]}|{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['lb1']:+.2f} (−{r['ret_margin']:.2f})|{YN(r['ok'])}|{YN(o['ok'])}|")
    L += ["", "* 하한 0.28이 작동한 세션.", "", f"K2 · {YN(K2)}", "", "## 크기를 재지 않는 정책 (판정 안 함, 같은 학습법, 4개 앙상블)", "",
          "|상한 · 조건|P 낙상 / return|넓은 U(0.28, 1.00) 낙상 / return|넓은 범위 − P [95%]|고정 U(0.28, 0.38) 낙상 / return|고정 − P [95%]|", "|---|---:|---:|---:|---:|---:|"]
    for cap in CAPS:
        for c in CONDS:
            p, b, x = P[(cap, c)], ev(cap, pre_broad(run) + "_ens", c), ev(cap, pre[0.28] + "_ens", c)
            db, dx = R.paired(b, p), R.paired(x, p)
            res[f"broad_{cap}_{c}"], res[f"fixed_{cap}_{c}"] = N.noninf(b, p), N.noninf(x, p)
            L.append(f"|{cap} · {c}|{R.falls(p)} / {mean(p):.2f}|{R.falls(b)} / {mean(b):.2f}|{db['mean']:+.2f} [{db['lo']:+.2f}, {db['hi']:+.2f}]|"
                     f"{R.falls(x)} / {mean(x):.2f}|{dx['mean']:+.2f} [{dx['lo']:+.2f}, {dx['hi']:+.2f}]|")
    L += ["", "## 세션 앙상블 대 넓은 범위 (판정 안 함)", "", "|상한 · 세션|낙상 세션 / 넓은 범위|return 차이 [95%]|", "|---|---:|---:|"]
    L += [f"|{cap} · {k}|{fx} / {fb}|{b['mean']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]|" for cap, k, c, b, fx, fb in adv]
    up, dn = sum(b["lo"] > 0 for _, _, _, b, _, _ in adv), sum(b["hi"] < 0 for _, _, _, b, _, _ in adv)
    sx, sb = sum(fx for *_, fx, _ in adv), sum(fb for *_, fb in adv)
    gain = "이득" if up > len(adv) / 2 and dn <= 3 and sx <= sb else ("이득 없음" if up <= 3 and sx >= sb else "섞임")
    L += ["", f"크기 식별의 값 (보조 질문) · {gain}: return이 높은 세션 {up}, 낮은 세션 {dn} (전체 {len(adv)}), 낙상 합 {sx} 대 {sb}"]
    res["size_gain"] = dict(verdict=gain, higher=up, lower=dn, n=len(adv), falls=(sx, sb))
    res["vs_broad"] = {f"{cap}_{k}": dict(mean=b["mean"], lo=b["lo"], hi=b["hi"], falls=(fx, fb)) for cap, k, c, b, fx, fb in adv}
    L += ["", "## 로그에서 (세션당 평균)", "", "|상한 · 조건|걷다가 넘어진 횟수|안정화 구간 낙상|걷는 시간 (초)|크기 오차 평균 [최소, 최대]|", "|---|---:|---:|---:|---:|"]
    for cap in CAPS:
        ident = json.loads((run / f"identification_{cap}.json").read_text())
        for c in CONDS:
            S = [s for s in ident.values() if s["cond"] == c]
            e = [s["A"]["err"] for s in S]
            L.append(f"|{cap} · {c}|{np.mean([s['falls_ident'] + s['falls_offset'] for s in S]):.1f}|{np.mean([s['settling'] for s in S]):.1f}|{np.mean([s['walk_s'] for s in S]):.0f}|"
                     f"{np.mean(e):+.3f} [{min(e):+.2f}, {max(e):+.2f}]|")
    L += ["", "## 동작 품질 (72시험)", "", "|상한 · 학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += [R.quality(f"{cap} · P · {c}", x) for (cap, c), x in P.items()]
    L += [R.quality(f"{cap} · {n} · {c}", ev(cap, n, c)) for cap, n, c in sorted(set(Q))]
    L += [R.quality(f"{cap} · 넓은 범위 · {c}", ev(cap, pre_broad(run) + "_ens", c)) for cap in CAPS for c in CONDS]
    passed = bool(V and K2)
    L[:0] = [f"# {os.environ.get('D96_TITLE', '한 가지 방법으로 세 상한 (설계 96)')}", "", f"**종합 판정** · {'통과' if passed else '미통과'} (V {YN(V)}, K2 {YN(K2)}).", ""]
    res.update(passed=passed, V=bool(V), K2=bool(K2))
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("\n".join(L))


def pre_broad(run):
    return (run / "broad.txt").read_text().split()[2]


if __name__ == "__main__":
    main()
