"""Design 141 (registered): report over the test conditions (cells_e.json of each condition root).
E1 (target, ALL K_p 0.35): the sum over the test conditions of (rule-E total falls - frozen total falls) in the pall35 cells is below 0
  and the upper end of its cell-bootstrap 95% interval (rng 141, 10000 resamples of the cells) is below 0.
E2 (non-inferiority): every other cell has rule-E total falls <= frozen total falls + 2, and every cell (pall35 included) has the
  paired return difference (rule E - frozen, 24 tests on the same seeds) with one-sided 95% lower bound (t, 23 df) >= -10% of the frozen
  mean return's magnitude (identical policies give 0).
Recorded: totals per fault family, excess falls over the oracle arm (frozen vs rule E), rule-E stop positions, route changes, quality of
the cells where rule E acts, per-nuisance sums. Design-142 options (defaults = design 141): D141_TITLE (report title), D141_RNG
(bootstrap seed). Usage: d141_report.py ROOT..."""
import json
import os
import sys
from pathlib import Path

import numpy as np

T95 = 1.7139  # one-sided 95%, 23 df
FAM = {"none": "고장 없음", "pcap": "상한", "leg": "다리 K_p 0", "pall": "ALL K_p"}


def fam(cell):
    return next(v for k, v in FAM.items() if cell.startswith(k))


def main():
    C = [json.loads((Path(r) / "cells_e.json").read_text(encoding="utf-8")) for r in sys.argv[1:]]
    rows = [(c["cond"], cell, v) for c in C for cell, v in c["cells"].items()]
    title = os.environ.get("D141_TITLE", "") or "설계 141 · 규칙 E (ALL 식별 걷기의 순차 멈춤) 대 얼린 방법"
    print(f"# {title}\n조건: {', '.join(c['cond'] for c in C)}; 칸 {len(rows)}\n")
    d = np.array([v["early"]["total"] - v["frozen"]["total"] for _, cell, v in rows if cell == "pall35"], float)
    rng = np.random.default_rng(int(os.environ.get("D141_RNG", "") or 141))
    bs = np.array([rng.choice(d, len(d)).sum() for _ in range(10000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    e1 = bool(d.sum() < 0 and hi < 0)
    fz35 = sum(v["frozen"]["total"] for _, cell, v in rows if cell == "pall35")
    print("## E1 · 목표 칸 ALL K_p 0.35 (조건마다 세션 1개)")
    print("|조건|얼린 합 (식별 + 시험)|규칙 E 합|차이|멈춘 로그 k|")
    print("|---|---:|---:|---:|---:|")
    for cond, cell, v in rows:
        if cell == "pall35":
            print(f"|{cond}|{v['frozen']['total']}|{v['early']['total']}|{v['early']['total'] - v['frozen']['total']:+d}|{v['k'] if v['applies'] else '–'}|")
    print(f"\nE1 {'met' if e1 else 'not met'}: 차이 합 {d.sum():+.0f} (얼린 {fz35}), 칸 bootstrap 95% [{lo:+.0f}, {hi:+.0f}]\n")
    bad_f, bad_r = [], []
    for cond, cell, v in rows:
        fzt, eat = v["frozen"]["total"], v["early"]["total"]
        if cell != "pall35" and eat > fzt + 2:
            bad_f.append(f"{cond}·{cell} {eat} vs {fzt}")
        a, b = np.array(v["early"]["rets"]), np.array(v["frozen"]["rets"])
        dd = a - b
        lb = dd.mean() - T95 * dd.std(ddof=1) / np.sqrt(len(dd)) if dd.std() > 0 else dd.mean()
        if lb < -0.10 * abs(b.mean()) - 1e-12:
            bad_r.append(f"{cond}·{cell} LB {lb:+.2f} (허용 {-0.10 * abs(b.mean()):+.2f})")
        v["lb"] = float(lb)
    e2 = not bad_f and not bad_r
    print(f"E2 {'met' if e2 else 'not met'}: 낙상 초과 칸 {len(bad_f)} ({'; '.join(bad_f) or '없음'}), return 하한 미달 칸 {len(bad_r)} ({'; '.join(bad_r) or '없음'})\n")
    print("## 고장 무리별 합 (시험 묶음, 적기만 함)")
    print("|무리|칸 n|규칙 E가 작동한 칸|얼린 식별 낙상|규칙 E 식별 낙상|얼린 시험 낙상|규칙 E 시험 낙상|오라클 시험 낙상|얼린 초과 낙상|규칙 E 초과 낙상|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fm in FAM.values():
        r = [v for _, cell, v in rows if fam(cell) == fm]
        o = sum(v["oracle_falls"] or 0 for v in r)
        fi, ei = sum(v["frozen"]["ident_falls"] for v in r), sum(v["early"]["ident_falls"] for v in r)
        ft, et = sum(v["frozen"]["test_falls"] for v in r), sum(v["early"]["test_falls"] for v in r)
        print(f"|{fm}|{len(r)}|{sum(v['applies'] for v in r)}|{fi}|{ei}|{ft}|{et}|{o}|{fi + ft - o:+d}|{ei + et - o:+d}|")
    print("\n## 규칙 E가 작동한 칸 (적기만 함)")
    print("|조건 · 칸|k|c (얼린 c)|경로 얼린 → 규칙 E|식별 낙상 얼린 → E|시험 낙상 얼린 → E|return 얼린 → E (하한)|행동 변화|흔들림 (rad/s)|속도 추종|")
    print("|---|---:|---|---|---|---|---|---:|---:|---:|")
    for cond, cell, v in rows:
        if v["applies"]:
            q = v["early"]["quality"]
            print(f"|{cond} · {cell}|{v['k']}|{v['c_e']:.2f} ({v['c_frozen']:.2f})|{v['frozen']['route']} → {v['early']['route']}|"
                  f"{v['frozen']['ident_falls']} → {v['early']['ident_falls']}|{v['frozen']['test_falls']} → {v['early']['test_falls']}|"
                  f"{v['frozen']['ret']:.2f} → {v['early']['ret']:.2f} ({v['lb']:+.2f})|{q['action_change']:.3f}|{q['sway']:.3f}|{q['track']:.2f}|")
    ch = [(cond, cell) for cond, cell, v in rows if v["frozen"]["route"] != v["early"]["route"]]
    print(f"\n경로가 바뀐 칸 {len(ch)}: {', '.join(f'{a}·{b}' for a, b in ch) or '없음'}")
    print("\n## 교란별 합 (적기만 함)")
    print("|교란|얼린 합|규칙 E 합|")
    print("|---|---:|---:|")
    for c in C:
        print(f"|{c['cond']}|{sum(v['frozen']['total'] for v in c['cells'].values())}|{sum(v['early']['total'] for v in c['cells'].values())}|")
    tf, te = sum(v["frozen"]["total"] for _, _, v in rows), sum(v["early"]["total"] for _, _, v in rows)
    print(f"\n전체 (식별 + 시험 낙상): 얼린 {tf}, 규칙 E {te}")
    print(f"\nVERDICT E1 {'met' if e1 else 'not met'} · E2 {'met' if e2 else 'not met'}")


if __name__ == "__main__":
    main()
