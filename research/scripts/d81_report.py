"""Design 81 report: upward-skewed retraining range and the reproducibility of the true-size reference.
Students alone at actual cap 0.37 with the design-66 nuisances (n) and without (0), 72 trials, 6 units paired by initial state.
- R (reference): the two replicate true-size runs (TA: same code and seeds as design 79 T; TB: PPO seed 2) each satisfy the
  design-79 rule against T (d79_t) in both conditions.
- S (main): in every design-80 session, the skewed students U(c, c + 0.10) (c = the session's corrected size) satisfy the
  design-79 rule against the pooled reference P = mean of T, TA, TB (per trial return and per trial falls) in the session's
  condition: falls <= falls_P + max(5, ceil(0.25 falls_P)) and the 95 % upper bound of the paired return difference >= 0.
Pass = S. Not judged: skewed vs T alone, skewed vs the design-80 student of the same session.
Usage: d81_report.py RUN_ROOT D79_ROOT D80_ROOT OUT_DIR"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402

WIDTH = 0.10


def pooled(*arms):
    out = []
    for rows in zip(*arms):
        assert len({r["seed"] for r in rows}) == 1 and len({r["unit"] for r in rows}) == 1
        np.testing.assert_allclose([r["initial"] for r in rows[1:]], [rows[0]["initial"]] * (len(rows) - 1), atol=1e-5)
        p = dict(rows[0])
        for k in ("ret", "falls", "secs", "dx", "dact", "tau", "sat", "rp"):
            p[k] = float(np.mean([r[k] for r in rows]))
        out.append(p)
    return out


def like(x, t):
    p = R.paired(x, t)
    fx, ft = sum(r["falls"] for r in x), sum(r["falls"] for r in t)
    margin = max(5, math.ceil(0.25 * ft))
    return dict(p, falls=(fx, ft), margin=margin, ok=bool(fx <= ft + margin and p["hi"] >= 0))


def row(lab, c):
    f = c["falls"]
    fs = f"{f[0]:g} / {f[1]:.1f}" if isinstance(f[1], float) else f"{f[0]} / {f[1]}"
    return (f"|{lab}|{' '.join(f'{v:+.2f}' for v in c['diff'])}|{c['mean']:+.2f}|[{c['lo']:+.2f}, {c['hi']:+.2f}]|{fs}|"
            f"{'만족' if c['ok'] else '불만족'}|")


def main():
    root, d79, d80, out = (Path(x) for x in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((d80 / "identification.json").read_text())
    head = "|비교|return 차이 단위별|평균|95% 구간|낙상 앞 / 뒤|기준|"
    L = ["# 위로 치우친 재학습 범위 + 참 크기 재현 (설계 81)", ""]
    res, qual = dict(R={}, S={}, vsT={}, vs80={}), {}
    T = {c: R.rows_of(d79, "0.37", "d79_t", c) for c in "n0"}
    TA = {c: R.rows_of(root, "0.37", "d81_ta", c) for c in "n0"}
    TB = {c: R.rows_of(root, "0.37", "d81_tb", c) for c in "n0"}
    P = {c: pooled(T[c], TA[c], TB[c]) for c in "n0"}
    L += ["## R · 참 크기 U(0.35, 0.39) 재현 (TA 같은 코드·seed, TB PPO seed 2; 기준 T = 설계 79)", "", head,
          "|---|---|---:|---:|---:|---|"]
    Rok = True
    for c in "n0":
        for name, x in (("TA", TA[c]), ("TB", TB[c])):
            k = like(x, T[c])
            Rok &= k["ok"]
            res["R"][f"{name}_{c}"] = k
            L.append(row(f"{name} − T · {R.COND[c]}", k))
    L += ["", f"R · {'만족' if Rok else '불만족'}", "",
          "## S · 세션별 치우친 범위 학생 vs 합친 기준 P = 평균(T, TA, TB) (실제 상한 0.37, 세션 조건)", "",
          "|세션|보정 크기|재학습 범위|return − P 단위별|평균|95% 구간|낙상 / P|기준|", "|---|---:|---|---|---:|---:|---:|---|"]
    Sok = True
    for key, s in ident.items():
        c, ctr = s["cond"], s["centre"]
        pref = f"d81_k{round(ctr * 100):03d}"
        x = R.rows_of(root, "0.37", pref, c)
        k = like(x, P[c])
        Sok &= k["ok"]
        res["S"][key] = dict(k, prefix=pref, lo=ctr, hi=round(ctr + WIDTH, 2))
        res["vsT"][key] = like(x, T[c])
        res["vs80"][key] = like(x, R.rows_of(d80, "0.37", s["prefix"], c))
        qual[(pref, c)] = x
        L.append(f"|{key}|{ctr:.2f}|U({ctr:.2f}, {ctr + WIDTH:.2f})|{' '.join(f'{v:+.2f}' for v in k['diff'])}|{k['mean']:+.2f}|"
                 f"[{k['lo']:+.2f}, {k['hi']:+.2f}]|{k['falls'][0]} / {k['falls'][1]:.1f}|{'만족' if k['ok'] else '불만족'}|")
    L += ["", f"S · {'만족' if Sok else '불만족'}", "", "## 보조 (판정 안 함) · 치우친 범위 학생 vs T 하나 (설계 80 F2와 같은 비교)", "",
          head, "|---|---|---:|---:|---:|---|"]
    L += [row(f"{key} − T", k) for key, k in res["vsT"].items()]
    L += ["", "## 보조 (판정 안 함) · 치우친 범위 학생 vs 같은 세션의 설계 80 학생 (보정 크기 ± 0.02)", "", head,
          "|---|---|---:|---:|---:|---|"]
    L += [row(f"{key} − 설계 80", k) for key, k in res["vs80"].items()]
    L += ["", "(이 표의 '기준' 칸은 설계 79 규칙을 그대로 적용한 값이며 판정에 쓰지 않는다.)", "", "## 동작 품질 (72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in "n0":
        for name, x in (("T 설계 79", T[c]), ("TA 재현", TA[c]), ("TB PPO seed 2", TB[c])):
            L.append(R.quality(f"{name} · {c}", x))
    for (p, c), x in sorted(qual.items()):
        L.append(R.quality(f"{p} · {c}", x))
    if Sok:
        rule = "1 · 통과 → 식별(설계 80) + 위로 치우친 재학습을 방법과 실기 계획에 넣는 안을 사용자에게 보고"
    elif Rok:
        rule = "2 · S 불만족, R 만족 → 참 크기는 재현되나 치우친 범위로는 못 따라감. 사용자 보고"
    else:
        rule = "3 · S 불만족, R 불만족 → 재학습 반복 간 차이가 큼. 사용자 보고"
    L[1:1] = ["", f"**종합 판정** · {'통과' if Sok else '미통과'} (S {'만족' if Sok else '불만족'}, R {'만족' if Rok else '불만족'}). "
              f"다음 단계 규칙: {rule}.", ""]
    res.update(passed=Sok, S_ok=Sok, R_ok=Rok, rule=rule)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
