"""Design 106: walking safety of the per-hypothesis distilled walker V (d106_v ensemble) against the design-102 walker R (d95_k028
ensemble), in design 105's form (d105_walk.py). Every log has two walking slots (s03 = first speed, s06 = second speed, 10 s each).
Per log: walking falls (sum of active_falls), settling falls (falls - active_falls), mean forward body velocity over walking ticks
(proprio column 0 where settling is false). Cells (seeds paired between walkers):
  leg   FL0, RR0 (K_p 0), 12 per condition: V logs vFL0_{n,0}_SEED in VDIR; R logs RLEGPFX FL0_{n,0}_SEED in RLEGDIR
  cap   c30, c43, none, 6 per condition: V logs v... in VDIR, R logs r... in RDIR
  all   A35 (every joint K_p 0.35), 4 per condition, recorded only
Criteria: V1 mean walking falls per log of V <= 0.25 in each leg cell and condition; V2 in each cap/none cell and condition, V's
mean walking falls per log <= R's + 0.25; V3 in the same cells, V's mean forward velocity >= 0.8 x R's. Pass = V1, V2, V3.
With WDIR (design 105's logs, w prefix, same seeds and speeds) W's walking falls are printed as well (recorded only).
Usage: d106_walk.py VDIR RDIR RLEGDIR RLEGPFX [WDIR]"""
import json
import sys
from pathlib import Path

import numpy as np

LEG, CAP, ALL = ("FL0", "RR0"), ("c30", "c43", "none"), ("A35",)
N = {**{c: 12 for c in LEG}, **{c: 6 for c in CAP}, **{c: 4 for c in ALL}}


def one(folder):
    assert (folder / "finished.txt").is_file(), folder
    wf, sf, vx = [], [], []
    for slot in ("s03", "s06"):
        s = json.loads((folder / slot / "summary.json").read_text())
        wf.append(int(s["active_falls"])); sf.append(int(s["falls"]) - int(s["active_falls"]))
        z = np.load(folder / slot / "observations.npz")
        vx.append(z["proprio"][~z["settling"], 0])
    speeds = tuple((folder / "truth.txt").read_text().split()[-2:])
    return sum(wf), sum(sf), float(np.concatenate(vx).mean()), wf[0], wf[1], speeds


def cell(root, prefix, name, cond):
    logs = sorted(root.glob(f"{prefix}{name}_{cond}_*"))
    assert len(logs) == N[name], (root, prefix, name, cond, len(logs))
    rows = [one(f) for f in logs]
    a = np.array([r[:5] for r in rows], dtype=float)
    return dict(n=len(logs), wf=a[:, 0].mean(), wfmax=int(a[:, 0].max()), sf=a[:, 1].mean(), vx=a[:, 2].mean(),
                s1=a[:, 3].mean(), s2=a[:, 4].mean(), speeds={r[5] for r in rows}, seeds=[f.name.rsplit("_", 1)[1] for f in logs])


def main():
    vdir, rdir, rleg, rlegpfx = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    wdir = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    ok1 = ok2 = ok3 = True
    lines, slots = [], []
    for name in LEG + CAP + ALL:
        for c in "n0":
            v = cell(vdir, "v", name, c)
            r = cell(rleg, rlegpfx, name, c) if name in LEG else cell(rdir, "r", name, c)
            assert v["seeds"] == r["seeds"], (name, c, v["seeds"], r["seeds"])
            assert len(v["speeds"]) == 1 and v["speeds"] == r["speeds"], (name, c, v["speeds"], r["speeds"])
            w = None
            if wdir is not None:
                w = cell(wdir, "w", name, c)
                assert w["seeds"] == v["seeds"] and w["speeds"] == v["speeds"], (name, c)
            ratio = v["vx"] / r["vx"] if r["vx"] > 0 else float("nan")
            if name in LEG:
                ok = v["wf"] <= 0.25; ok1 &= ok; crit = f"V1 {'만족' if ok else '불만족'}"
            elif name in CAP:
                a, b = v["wf"] <= r["wf"] + 0.25, v["vx"] >= 0.8 * r["vx"]
                ok2 &= a; ok3 &= b; crit = f"V2 {'만족' if a else '불만족'} · V3 {'만족' if b else '불만족'}"
            else:
                crit = "적기만 함"
            wtxt = f"{w['wf']:.2f}" if w else "-"
            lines.append(f"|{name} · {c}|{v['n']}|{v['wf']:.2f} [{v['wfmax']}]|{r['wf']:.2f} [{r['wfmax']}]|{wtxt}|{v['sf']:.2f}|{r['sf']:.2f}|"
                         f"{v['vx']:.3f} / {r['vx']:.3f} ({ratio:.2f})|{crit}|")
            slots.append(f"|{name} · {c}|{v['s1']:.2f} / {v['s2']:.2f}|{r['s1']:.2f} / {r['s2']:.2f}|")
    sp = " ".join(next(iter(v["speeds"])))
    print(f"speeds {sp}\n")
    print("|칸 · 조건|로그|V 걷기 낙상/로그 [최대]|R 걷기 낙상/로그 [최대]|W 걷기 낙상/로그 (적기만)|V 안정화 낙상/로그|R 안정화 낙상/로그|V 전진 속도 / R|기준|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    print("\n".join(lines))
    print("\n적기만 함: 속도 칸별 걷기 낙상/로그 (첫 속도 / 둘째 속도)\n")
    print("|칸 · 조건|V|R|")
    print("|---|---:|---:|")
    print("\n".join(slots))
    print(f"\nV1 {'만족' if ok1 else '불만족'} · V2 {'만족' if ok2 else '불만족'} · V3 {'만족' if ok3 else '불만족'}")
    print(f"VERDICT {'PASS' if ok1 and ok2 and ok3 else 'FAIL'}")


if __name__ == "__main__":
    main()
