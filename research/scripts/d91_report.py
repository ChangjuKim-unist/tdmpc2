"""Design 91 report: seed-ensemble students retrained on the design-90 short-log ranges U(c - 0.02, c + 0.08), tested at the true cap
(0.36, 0.43) in their session's condition, against the true-size 3-seed ensemble P (d89_t_ens3, d85_t_ens3).
V: P falls <= 25 (n) and <= 5 (0) at each cap. K2 (pass, with V): every session non-inferior to P (d89_report.noninf). Also the
design 79-88 rule on the same data (like_true: 95% upper bound of return - P >= 0), reported, not judged.
Falls = falls while the student controls; settling = falls in the 0.5 s after a reset (total_falls - active_falls).
Usage: d91_report.py RUN_ROOT OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402

# session: (design-90 short c of replicate A, student prefix)
SESSIONS = {
    "0.36": dict(P="d89_t_ens3", n1=(0.34, "d91_k032"), n2=(0.36, "d91_k034"), n3=(0.33, "d89_k031"),
                 o1=(0.32, "d91_k030"), o2=(0.37, "d89_k035"), o3=(0.32, "d91_k030")),
    "0.43": dict(P="d85_t_ens3", n1=(0.45, "d85_k043"), n2=(0.40, "d85_k038"), n3=(0.39, "d91_k037"),
                 o1=(0.35, "d89_k033"), o2=(0.38, "d89_k036"), o3=(0.41, "d85_k039"))}


def settling(root, cap, name, cond):
    s = 0
    for u in R.UNITS:
        d = json.loads((root / "eval" / cap / str(u) / f"{name}_{cond}_s0" / "planner_eval.json").read_text())
        s += sum(r["total_falls"] - r["active_falls"] for r in d["rows"])
    return s


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    L, res, V, K2 = [], {}, True, True
    for cap, S in SESSIONS.items():
        P = {c: R.rows_of(root, cap, S["P"], f"{c}_s0") for c in "n0"}
        f = {c: R.falls(P[c]) for c in "n0"}
        v = f["n"] <= 25 and f["0"] <= 5
        V &= v
        L += [f"## 실제 상한 {cap}", "", f"기준 P(참 크기 seed 1–3 앙상블) 낙상: 교란 {f['n']}(한도 25), 교란 없음 {f['0']}(한도 5). V {'만족' if v else '불만족'}. "
              f"안정화 구간 낙상 {settling(root, cap, S['P'], 'n')}, {settling(root, cap, S['P'], '0')}.", "",
              "|세션|짧은 c|범위|실제 값의 위치|앙상블 낙상 (안정화)|P 낙상|return − P [95%]|한쪽 95% 하한 (허용)|K2|이전 규칙|",
              "|---|---:|---|---:|---:|---:|---:|---:|---|---|"]
        Q = {}
        for key in ("n1", "n2", "n3", "o1", "o2", "o3"):
            c, pre = S[key]
            cond, lo = ("n" if key[0] == "n" else "0"), round(c - 0.02, 2)
            assert pre.endswith(f"k{round(lo * 100):03d}"), (key, c, pre)
            x = R.rows_of(root, cap, f"{pre}_ens", f"{cond}_s0")
            r, old = N.noninf(x, P[cond]), R.like_true(x, P[cond])
            K2 &= r["ok"]
            Q[(pre, cond)] = x
            res[f"{cap}_{cond}{key[1]}"] = dict(r, c=c, prefix=pre, old_ok=old["ok"])
            L.append(f"|{cond}{key[1]}|{c:.2f}|U({lo:.2f}, {lo + 0.10:.2f})|+{float(cap) - lo:.2f}|{R.falls(x)} ({settling(root, cap, pre + '_ens', cond)})|"
                     f"{r['falls'][1]}|{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['lb1']:+.2f} (−{r['ret_margin']:.2f})|"
                     f"{'만족' if r['ok'] else '불만족'}|{'만족' if old['ok'] else '불만족'}|")
        L += ["", "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"] + [R.quality(f"P · {c}", P[c]) for c in "n0"]
        L += [R.quality(f"{p}_ens · {c}", x) for (p, c), x in sorted(Q.items())] + [""]
    passed = bool(V and K2)
    L[:0] = ["# 짧은 로그 범위의 보행 (설계 91)", "", f"**종합 판정** · {'통과' if passed else '미통과'} (V {'만족' if V else '불만족'}, K2 {'만족' if K2 else '불만족'}).", ""]
    res.update(passed=passed, V=bool(V), K2=bool(K2))
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
