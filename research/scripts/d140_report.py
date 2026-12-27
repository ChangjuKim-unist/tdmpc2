"""Design 140 (registered): the end-to-end report over all condition roots (cells.json from d140_cell.py).
Hypotheses (test set = t1-t4 and h3; dev set recorded with the same numbers):
  H1a  total falls of the frozen method (identification-walk falls + walking falls of its routed policy in the 24 test episodes of
       the cell) summed over the test cells < walking falls of the nominal policy in the same episodes;
  H1b  the same against the broad-range policy;
  H2   return non-inferior to the broad-range policy: over the (cell, unit) pairs of the test set, the one-sided 95% lower bound of the
       mean of (method - broad) unit returns >= -10% of the broad mean unit return;
  H3   gap to the oracle per cell (reported, no criterion).
Failure map per set (one session per cell, so rankings use marginals): per fault pooled over the set's nuisances and per nuisance pooled
over faults, ranked by summed excess falls (method total - oracle) and then by mean return gap (oracle - method); a fault counts as a
target candidate only if its excess falls are > 0 in at least 2 nuisances of the set ("2+"); the cell table is printed with n.
Recorded: per fault family the arms' falls, returns and motion quality; decision outcomes, decision time, identification-walk and
stand-interval falls; a paired bootstrap (cells, 10000 draws, rng 140) of the fall differences.
Usage (simdist image): d140_report.py ROOT [ROOT ...] > report.txt"""
import json
import math
import sys
from pathlib import Path

import numpy as np

FAM = (("none", "고장 없음"), ("pcap", "상한"), ("leg", "다리 K_p 0"), ("pall", "ALL K_p"))
ARMS = ("method", "nominal", "broad", "oracle")
ARMK = {"method": "방법", "nominal": "공칭", "broad": "넓은 범위", "oracle": "오라클"}


def tcrit(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.95, df))
    except ImportError:
        return 1.645 + 1.6 / max(df, 1)


def fam(cell):
    return next(k for k, _ in FAM if cell.startswith(k))


def load(roots):
    rows = []
    for r in roots:
        d = json.loads((Path(r) / "cells.json").read_text())
        for cell, c in d["cells"].items():
            rows.append(dict(cond=d["cond"], set=d["set"], cell=cell, **c))
    return rows


def falls(c, arm):
    return c["total_method"] if arm == "method" else c["arms"][arm]["falls"]


def hyp(rows, label):
    m = sum(falls(c, "method") for c in rows)
    nom = sum(falls(c, "nominal") for c in rows)
    br = sum(falls(c, "broad") for c in rows)
    orc = sum(falls(c, "oracle") for c in rows)
    ident = sum(c["ident_falls"] for c in rows)
    d = np.array([[falls(c, "method") - falls(c, "nominal"), falls(c, "method") - falls(c, "broad")] for c in rows], float)
    rng = np.random.default_rng(140)
    bs = np.array([d[rng.integers(0, len(d), len(d))].sum(0) for _ in range(10000)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    pairs = [(mu["ret"], bu["ret"]) for c in rows for mu, bu in zip(c["arms"]["method"]["units"], c["arms"]["broad"]["units"])]
    x = np.array([a - b for a, b in pairs])
    lb = float(x.mean() - tcrit(len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    bmean = float(np.mean([b for _, b in pairs]))
    h1a, h1b, h2 = m < nom, m < br, lb >= -0.10 * bmean
    print(f"\n### 가설 ({label}, 칸 {len(rows)}, 짝 {len(x)})")
    print("|비교|방법 낙상 (식별 걷기 포함)|상대 낙상|차이 [칸 bootstrap 95%]|판정|")
    print("|---|---:|---:|---:|---|")
    print(f"|H1a 대 공칭|{m} (식별 {ident})|{nom}|{m - nom} [{lo[0]:.0f}, {hi[0]:.0f}]|{'만족' if h1a else '불만족'}|")
    print(f"|H1b 대 넓은 범위|{m} (식별 {ident})|{br}|{m - br} [{lo[1]:.0f}, {hi[1]:.0f}]|{'만족' if h1b else '불만족'}|")
    print(f"\nH2 return 방법 − 넓은 범위 평균 {x.mean():+.2f}, 한쪽 95% 하한 {lb:+.2f}, 허용 {-0.10 * bmean:+.2f} (넓은 범위 평균 {bmean:.2f}) → "
          f"{'만족' if h2 else '불만족'}")
    print(f"참고: 오라클 낙상 합 {orc}, 방법 − 오라클 {m - orc}")
    return h1a, h1b, h2


def failure_map(rows, label, top):
    for c in rows:
        c["excess"] = falls(c, "method") - falls(c, "oracle")
        c["rgap"] = c["arms"]["oracle"]["ret"] - c["arms"]["method"]["ret"]
    for key, name in (("cell", "고장별 (교란을 모음)"), ("cond", "교란별 (고장을 모음)")):
        agg = {}
        for c in rows:
            a = agg.setdefault(c[key], dict(ex=0, rg=[], pos=0, n=0, ident=0))
            a["ex"] += c["excess"]
            a["rg"].append(c["rgap"])
            a["pos"] += c["excess"] > 0
            a["n"] += 1
            a["ident"] += c["ident_falls"]
        rk = sorted(agg.items(), key=lambda kv: (-kv[1]["ex"], -np.mean(kv[1]["rg"])))
        print(f"\n### 실패 지도 · {name} ({label}; 초과 낙상 = 방법 총 낙상 − 오라클 시험 낙상)")
        print("|순위|" + ("고장" if key == "cell" else "교란") + "|칸 n|초과 낙상 합|초과 > 0인 칸|그중 식별 걷기 낙상|return 차이 평균 (오라클 − 방법)|목표 후보 (2+)|")
        print("|---:|---|---:|---:|---:|---:|---:|---|")
        for j, (k, a) in enumerate(rk, 1):
            cand = "예" if key == "cell" and a["pos"] >= 2 and a["ex"] > 0 else ("–" if key != "cell" else "아니오")
            print(f"|{j}|{k}|{a['n']}|{a['ex']:+d}|{a['pos']}|{a['ident']}|{np.mean(a['rg']):+.2f}|{cand}|")
        if key == "cell":
            tg = [k for k, a in rk if a["pos"] >= 2 and a["ex"] > 0]
            print(f"\nTARGET {label}: {tg[0] if tg else 'none'}")
    rk = sorted(rows, key=lambda c: (-c["excess"], -c["rgap"]))
    print(f"\n### 칸 표 ({label}, 칸마다 세션 n = 1, 팔마다 시험 24회; 초과 낙상 순 위 {top}칸)")
    print("|순위|교란 · 고장|경로 · 결과|식별 걷기 낙상|방법 시험 낙상|오라클 낙상|초과 낙상|return 차이 (오라클 − 방법)|")
    print("|---:|---|---|---:|---:|---:|---:|---:|")
    for j, c in enumerate(rk[:top], 1):
        print(f"|{j}|{c['cond']} · {c['cell']}|{c['route']} · {c['outcome']}|{c['ident_falls']}|{c['arms']['method']['falls']}|"
              f"{c['arms']['oracle']['falls']}|{c['excess']:+d}|{c['rgap']:+.2f}|")
    return rk


def families(rows, label):
    print(f"\n### 고장 무리별 ({label})")
    print("|무리|칸 n|팔|시험 낙상 (24회당)|정지 구간 낙상|return|행동 변화|토크 (N·m)|흔들림 (rad/s)|속도 추종|")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, lab in FAM:
        cs = [c for c in rows if fam(c["cell"]) == k]
        if not cs:
            continue
        for arm in ARMS:
            a = [c["arms"][arm] for c in cs]
            print(f"|{lab}|{len(cs)}|{ARMK[arm]}|{np.mean([x['falls'] for x in a]):.2f}|{np.mean([x['settling'] for x in a]):.2f}|"
                  f"{np.mean([x['ret'] for x in a]):.2f}|{np.mean([x['action_change'] for x in a]):.3f}|{np.mean([x['torque'] for x in a]):.2f}|"
                  f"{np.mean([x['sway'] for x in a]):.3f}|{np.mean([x['track'] for x in a]):.2f}|")
    print(f"\n|무리 ({label})|세션 n|맞음|대체 G|놓침|틀림|판정까지 걷기 평균 (초)|식별 걷기 낙상 평균|식별 정지 구간 낙상 평균|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, lab in FAM:
        cs = [c for c in rows if fam(c["cell"]) == k]
        if not cs:
            continue
        n = len(cs)
        sh = {o: sum(c["outcome"] == o for c in cs) / n for o in ("right", "fallback", "missed", "wrong")}
        print(f"|{lab}|{n}|{sh['right']:.0%}|{sh['fallback']:.0%}|{sh['missed']:.0%}|{sh['wrong']:.0%}|{np.mean([c['decision_s'] for c in cs]):.1f}|"
              f"{np.mean([c['ident_falls'] for c in cs]):.2f}|{np.mean([c['ident_settling'] for c in cs]):.2f}|")


def main():
    rows = load(sys.argv[1:])
    conds = sorted({(c["set"], c["cond"]) for c in rows})
    print("# 설계 140 · 고정한 방법의 끝에서 끝까지 평가")
    print("조건: " + ", ".join(f"{s} {c}" for s, c in conds) + f"; 칸 {len(rows)}")
    res = {}
    for label, key in (("시험 묶음", "test"), ("개발 묶음 (기록)", "dev")):
        rs = [c for c in rows if c["set"] == key]
        if rs:
            res[key] = hyp(rs, label)
    for label, key in (("개발 묶음", "dev"), ("시험 묶음", "test")):
        rs = [c for c in rows if c["set"] == key]
        if rs:
            failure_map(rs, label, 15)
            families(rs, label)
    t = res.get("test")
    if t:
        print(f"\nVERDICT H1a {'met' if t[0] else 'not met'} · H1b {'met' if t[1] else 'not met'} · H2 {'met' if t[2] else 'not met'}")


if __name__ == "__main__":
    main()
