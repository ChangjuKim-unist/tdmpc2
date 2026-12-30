"""Design 143 (registered): walking quality of the identification walker W (d143_ka ensemble: cap U(0.28, 0.38) rows mixed with
every-joint K_p U(0.30, 0.80) rows, the d121_ka recipe) against the current walker R (d95_k028 ensemble), local RTX 3060.

Logs RUN/logs/{w|r}{CELL}_{NUI}_{SEED} (d107_log_job.sh through d143_log.sh): two 10-s walking slots (s03 = 0.9 m/s, s06 = 1.2 m/s)
with the re-stand harness, seeds paired between walkers. Cells: none; cap c30, c36, c43; leg FR0, RR0 (K_p 0); ALL A35, A50, A75
(every joint K_p). Dev nuisances 0, n, h1, h2, d1, d2 (d140_lib), two logs per cell, walker and nuisance.
Per log: walking falls (sum of active_falls), settling falls (falls - active_falls), mean forward body velocity over walking ticks
(proprio column 0 where settling is false, both slots pooled), mean roll-pitch rate |base_ang_vel x, y| over walking ticks, cap reach
(mean of the slots' cap_active_joint_fraction), walking seconds and partial slots (the collector stops at 6000 control steps; a slot
that falls too often to reach 10 s of walking ends with incomplete.json, read the same way and counted).
Criteria (families pooled over cells, nuisances and logs; W and R on the same seeds):
  W1 (target, ALL family): W walking falls <= 0.5 x R walking falls, and W < R in at least 5 of the 6 nuisances.
  W2 (no worse elsewhere): in each of the none, cap and leg families, W walking falls <= R + max(2, ceil(0.25 R)), and W mean forward
     velocity >= 0.8 x R's.
  W3 (walks under ALL, does not just stand): in the ALL family, W mean forward velocity >= 0.8 x R's.
  Pass = W1, W2, W3. Checks (exit 1 on failure): every expected log finished; truth.txt has the cell's cap, K_p fault, nuisance,
  seed, 10 s, the walker's members, speeds 0.9 1.2 and the re-stand word; no PhysX GPU error in any slot run log.
Execution record (2026-12-30, before any verdict): a slot in which the robot never leaves reset settling (d66_validate raises
  "no controlled ticks after reset settling"; seen for both walkers at cap 0.30 under d1) writes neither summary.json nor
  incomplete.json. It is read from observations.npz with the registered definitions: walking seconds 0, walking falls 0, settling
  falls = all falls, no walking ticks (a log with no walking tick in either slot has forward velocity 0), cap reach undefined
  (left out of the cap mean). The check accepts such a slot only with that validator message in run.log and settling true on every
  tick. These slots are counted per walker and family in a separate table (not a criterion).
Usage: d143_walk.py RUN"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402

CELLS = [("none", 1.00, "ALL:1.0"), ("c30", 0.30, "ALL:1.0"), ("c36", 0.36, "ALL:1.0"), ("c43", 0.43, "ALL:1.0"),
         ("FR0", 1.00, "FR:0"), ("RR0", 1.00, "RR:0"), ("A35", 1.00, "ALL:0.35"), ("A50", 1.00, "ALL:0.50"), ("A75", 1.00, "ALL:0.75")]
FAM = {"none": ["none"], "cap": ["c30", "c36", "c43"], "leg": ["FR0", "RR0"], "all": ["A35", "A50", "A75"]}
FAMK = {"none": "고장 없음", "cap": "상한", "leg": "다리 K_p 0", "all": "ALL K_p"}
NUIS = ["0", "n", "h1", "h2", "d1", "d2"]
WALKERS = {"r": "d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4", "w": "d143_ka_p1,d143_ka_p2,d143_ka_p3,d143_ka_p4"}
NLOG = 2
PHYSX = re.compile("fail to launch|Cuda context manager error")


def seed(ni, fi, j):
    return 243000 + 1000 * ni + 10 * (fi + 1) + j


def plan():
    """(walker, cell, alpha, leg, nuisance name, d66 string, condition letter, seed, log name) for every log of the design."""
    nui = {c[0]: c[1] for c in L.CONDS}
    out = []
    for ni, nn in enumerate(NUIS):  # walkers innermost, so that a partial run is paired
        for fi, (cell, alpha, leg) in enumerate(CELLS):
            for j in range(1, NLOG + 1):
                for w in WALKERS:
                    s = seed(ni, fi, j)
                    out.append((w, cell, alpha, leg, nn, nui[nn], "0" if nn == "0" else "n", s, f"{w}{cell}_{nn}_{s}"))
    return out


NOTICK = "no controlled ticks after reset settling"


def notick(folder, slot):
    """True when the slot never left reset settling (validator message in run.log, settling on every tick, no summary files)."""
    d = folder / slot
    if (d / "summary.json").is_file() or (d / "incomplete.json").is_file() or not (d / "observations.npz").is_file():
        return False
    if NOTICK not in (d / "run.log").read_text(errors="replace"):
        return False
    with np.load(d / "observations.npz") as z:
        return bool(z["settling"].astype(bool).all())


def one(folder):
    wf = sf = part = nt = 0
    act = 0.0
    vx, rp, cap = [], [], []
    for slot in ("s03", "s06"):
        if notick(folder, slot):  # execution record: never left reset settling; registered definitions read from observations.npz
            nt += 1
            with np.load(folder / slot / "observations.npz") as z:
                sf += int(z["fall_after"].sum())
            continue
        f = folder / slot / "summary.json"
        if not f.is_file():  # the collector ran out of control steps (6000) before 10 s of walking: partial log (incomplete.json)
            f, part = folder / slot / "incomplete.json", part + 1
        s = json.loads(f.read_text())
        act += float(s["active_seconds"])
        wf += int(s["active_falls"]); sf += int(s["falls"]) - int(s["active_falls"])
        cap.append(float(s["cap_active_joint_fraction"]))
        with np.load(folder / slot / "observations.npz") as z:
            walk = ~z["settling"].astype(bool)
            vx.append(z["proprio"][walk, 0]); rp.append(np.abs(z["proprio"][walk, 3:5]).mean(1))
    vx, rp = (np.concatenate(vx), np.concatenate(rp)) if vx else (np.zeros(0), np.zeros(0))
    return dict(wf=wf, sf=sf, part=part, nt=nt, act=act, vx=float(vx.mean()) if vx.size else 0.0,
                rp=float(rp.mean()) if rp.size else float("nan"), cap=float(np.mean(cap)) if cap else float("nan"))


def check(folder, w, alpha, leg, d66, s):
    bad = []
    if not (folder / "finished.txt").is_file():
        return ["not finished"]
    t = (folder / "truth.txt").read_text().split()
    want = ["%.2f" % alpha, leg, d66 or "none", str(s), "10"]
    got = ["%.2f" % float(t[0]), t[1], t[2], t[3], t[4]]
    if got != want:
        bad.append(f"truth {got} != {want}")
    if not t[5].startswith(WALKERS[w] + "/") or "speeds 0.9 1.2" not in " ".join(t) or t[-1] != "restand":
        bad.append("truth walker/speeds/restand: " + " ".join(t))
    for slot in ("s03", "s06"):
        if PHYSX.search((folder / slot / "run.log").read_text(errors="replace")):
            bad.append(f"PhysX GPU error in {slot}")
        if not ((folder / slot / "summary.json").is_file() or (folder / slot / "incomplete.json").is_file() or notick(folder, slot)):
            bad.append(f"no summary in {slot}")
    return bad


def main():
    run = Path(sys.argv[1])
    rows, bad = [], []
    for w, cell, alpha, leg, nn, d66, letter, s, name in plan():
        f = run / "logs" / name
        b = check(f, w, alpha, leg, d66, s) if f.is_dir() else ["missing"]
        if b:
            bad.append(f"{name}: {'; '.join(b)}")
            continue
        rows.append(dict(w=w, cell=cell, nui=nn, seed=s, **one(f)))
    if bad:
        print(f"CHECK FAIL: {len(bad)} logs"); print("\n".join("  " + x for x in bad[:30])); sys.exit(1)
    print(f"CHECK ok: {len(rows)} logs (truth, finished, no PhysX error)\n")

    def sel(w, cells, nui=None):
        return [r for r in rows if r["w"] == w and r["cell"] in cells and (nui is None or r["nui"] == nui)]

    def tot(w, cells, nui=None):
        return sum(r["wf"] for r in sel(w, cells, nui))

    def vel(w, cells):
        return float(np.mean([r["vx"] for r in sel(w, cells)]))

    print("# 설계 143 · ALL에 강한 식별 걷기 (W = d143_ka) 대 지금 걷기 (R = d95_k028), 개발 교란 6개\n")
    print("## 고장 무리별 (교란 6개 × 칸 × 로그 2개, 같은 시드)")
    print("|무리|로그 수 (팔마다)|R 걷기 낙상|W 걷기 낙상|R 전진 속도 (m/s)|W 전진 속도 (m/s)|R 정지 구간 낙상|W 정지 구간 낙상|R 걷기 초|W 걷기 초|R 부분 슬롯|W 부분 슬롯|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, cells in FAM.items():
        sm = lambda w, key: sum(r[key] for r in sel(w, cells))  # noqa: E731
        print(f"|{FAMK[k]}|{len(sel('r', cells))}|{tot('r', cells)}|{tot('w', cells)}|{vel('r', cells):.3f}|{vel('w', cells):.3f}|"
              f"{sm('r', 'sf')}|{sm('w', 'sf')}|{sm('r', 'act'):.0f}|{sm('w', 'act'):.0f}|{sm('r', 'part')}|{sm('w', 'part')}|")
    print("\n## 걷기 틱이 없는 슬롯 (정지 구간을 못 벗어남; 실행 기록, 판정 기준 아님)")
    print("|무리|R 슬롯|W 슬롯|")
    print("|---|---:|---:|")
    for k, cells in FAM.items():
        print(f"|{FAMK[k]}|{sum(r['nt'] for r in sel('r', cells))}|{sum(r['nt'] for r in sel('w', cells))}|")
    A = FAM["all"]
    rA, wA = tot("r", A), tot("w", A)
    wins = sum(tot("w", A, n) < tot("r", A, n) for n in NUIS)
    w1 = bool(wA <= 0.5 * rA and wins >= 5)
    w2, why2 = True, []
    for k in ("none", "cap", "leg"):
        r_, w_ = tot("r", FAM[k]), tot("w", FAM[k])
        okf = w_ <= r_ + max(2, math.ceil(0.25 * r_))
        okv = vel("w", FAM[k]) >= 0.8 * vel("r", FAM[k])
        w2 = w2 and okf and okv
        why2.append(f"{FAMK[k]} 낙상 {w_} (허용 {r_ + max(2, math.ceil(0.25 * r_))}) {'예' if okf else '아니오'}, 속도 {vel('w', FAM[k]):.3f} "
                    f"(허용 {0.8 * vel('r', FAM[k]):.3f}) {'예' if okv else '아니오'}")
    w3 = bool(vel("w", A) >= 0.8 * vel("r", A))
    print(f"\nW1 {'met' if w1 else 'not met'}: ALL 무리 걷기 낙상 W {wA} 대 R {rA} (허용 {0.5 * rA:.1f}), W < R인 교란 {wins} / 6 (필요 5)")
    print(f"W2 {'met' if w2 else 'not met'}: " + "; ".join(why2))
    print(f"W3 {'met' if w3 else 'not met'}: ALL 무리 전진 속도 W {vel('w', A):.3f} 대 R {vel('r', A):.3f} (허용 {0.8 * vel('r', A):.3f})")
    print("\n## ALL 무리 교란별 걷기 낙상 (적기만 함)")
    print("|교란|R|W|")
    print("|---|---:|---:|")
    for n in NUIS:
        print(f"|{n}|{tot('r', A, n)}|{tot('w', A, n)}|")
    print("\n## 칸별 (교란 6개 합 또는 평균, 적기만 함)")
    print("|칸|R 걷기 낙상|W 걷기 낙상|R 전진 속도|W 전진 속도|R 흔들림 (rad/s)|W 흔들림 (rad/s)|R 상한 도달|W 상한 도달|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cell, _, _ in CELLS:
        r_, w_ = sel("r", [cell]), sel("w", [cell])
        m = lambda xs, k: float(np.nanmean([x[k] for x in xs])) if any(x[k] == x[k] for x in xs) else float("nan")  # noqa: E731
        print(f"|{cell}|{sum(x['wf'] for x in r_)}|{sum(x['wf'] for x in w_)}|{m(r_, 'vx'):.3f}|{m(w_, 'vx'):.3f}|{m(r_, 'rp'):.3f}|"
              f"{m(w_, 'rp'):.3f}|{m(r_, 'cap'):.3f}|{m(w_, 'cap'):.3f}|")
    print("\n## 칸 × 교란 걷기 낙상 R / W (적기만 함)")
    print("|칸|" + "|".join(NUIS) + "|")
    print("|---|" + "---:|" * len(NUIS))
    for cell, _, _ in CELLS:
        print(f"|{cell}|" + "|".join(f"{sum(x['wf'] for x in sel('r', [cell], n))} / {sum(x['wf'] for x in sel('w', [cell], n))}" for n in NUIS) + "|")
    Path(run / "walk.json").write_text(json.dumps(rows, indent=0) + "\n")
    print(f"\nVERDICT W1 {'met' if w1 else 'not met'} · W2 {'met' if w2 else 'not met'} · W3 {'met' if w3 else 'not met'}"
          f" -> {'PASS' if w1 and w2 and w3 else 'FAIL'}")


if __name__ == "__main__":
    main()
