"""Design 105: walking safety of the identification walker W (d105_w ensemble) against the design-102 walker R (d95_k028 ensemble).

Every log has two walking slots (s03 = 0.9 m/s, s06 = 1.2 m/s, 10 s each). Per log: walking falls (sum of active_falls), settling
falls (falls - active_falls) and the mean forward body velocity over walking ticks (proprio column 0 where settling is false; the
same units for both walkers, so only ratios are used). Cells (seeds paired between walkers):
  leg   FL0, RR0 (K_p 0): W logs wFL0_{n,0}_SEED here, R logs sFL0_{n,0}_SEED of design 104 (12 per condition)
  cap   c30, c43 (torque cap 0.30, 0.43) and none (no fault): w/r CELL_{n,0}_SEED here (6 per condition)
  all   A35 (every joint K_p 0.35): w/r A35_{n,0}_SEED here (4 per condition), recorded only
Criteria: W1 mean walking falls per log of W <= 0.25 in each leg cell and condition; W2 in each cap/none cell and condition, mean
walking falls per log of W <= R's + 0.25; W3 in the same cells, W's mean forward velocity >= 0.8 x R's. Pass = W1, W2, W3.
Usage: d105_walk.py LOGS D104_LOGS"""
import json
import sys
from pathlib import Path

import numpy as np

LEG, CAP, ALL = ("FL0", "RR0"), ("c30", "c43", "none"), ("A35",)
N = {**{c: 12 for c in LEG}, **{c: 6 for c in CAP}, **{c: 4 for c in ALL}}


def one(folder):
    assert (folder / "finished.txt").is_file(), folder
    wf = sf = 0
    vx = []
    for slot in ("s03", "s06"):
        s = json.loads((folder / slot / "summary.json").read_text())
        wf += int(s["active_falls"]); sf += int(s["falls"]) - int(s["active_falls"])
        z = np.load(folder / slot / "observations.npz")
        vx.append(z["proprio"][~z["settling"], 0])
    return wf, sf, float(np.concatenate(vx).mean())


def cell(root, prefix, name, cond):
    logs = sorted(root.glob(f"{prefix}{name}_{cond}_*"))
    assert len(logs) == N[name], (prefix, name, cond, len(logs))
    rows = np.array([one(f) for f in logs], dtype=float)
    return dict(n=len(logs), wf=rows[:, 0].mean(), wfmax=int(rows[:, 0].max()), sf=rows[:, 1].mean(), vx=rows[:, 2].mean(),
                seeds=[f.name.rsplit("_", 1)[1] for f in logs])


def main():
    here, d104 = Path(sys.argv[1]), Path(sys.argv[2])
    ok1 = ok2 = ok3 = True
    print("|칸 · 조건|로그|W 걷기 낙상/로그 [최대]|R 걷기 낙상/로그 [최대]|W 안정화 낙상/로그|R 안정화 낙상/로그|W 전진 속도 / R|기준|")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for name in LEG + CAP + ALL:
        for c in "n0":
            w = cell(here, "w", name, c)
            r = cell(d104, "s", name, c) if name in LEG else cell(here, "r", name, c)
            assert w["seeds"] == r["seeds"], (name, c, w["seeds"], r["seeds"])
            ratio = w["vx"] / r["vx"] if r["vx"] > 0 else float("nan")
            if name in LEG:
                ok = w["wf"] <= 0.25; ok1 &= ok; crit = f"W1 {'만족' if ok else '불만족'}"
            elif name in CAP:
                a, b = w["wf"] <= r["wf"] + 0.25, w["vx"] >= 0.8 * r["vx"]
                ok2 &= a; ok3 &= b; crit = f"W2 {'만족' if a else '불만족'} · W3 {'만족' if b else '불만족'}"
            else:
                crit = "적기만 함"
            print(f"|{name} · {c}|{w['n']}|{w['wf']:.2f} [{w['wfmax']}]|{r['wf']:.2f} [{r['wfmax']}]|{w['sf']:.2f}|{r['sf']:.2f}|"
                  f"{w['vx']:.3f} / {r['vx']:.3f} ({ratio:.2f})|{crit}|")
    print(f"\nW1 {'만족' if ok1 else '불만족'} · W2 {'만족' if ok2 else '불만족'} · W3 {'만족' if ok3 else '불만족'}")
    print(f"VERDICT {'PASS' if ok1 and ok2 and ok3 else 'FAIL'}")


if __name__ == "__main__":
    main()
