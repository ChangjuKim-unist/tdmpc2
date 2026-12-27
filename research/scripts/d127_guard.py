"""Design 127: the guarded fallback G built from two tested ensembles on the same evaluation seeds. Per cap, condition and unit (one
robot = one unit's 12 tests in the order they ran: 6 seeds at 0.3 m/s, then the same 6 at 0.6 m/s) G uses the first ensemble FIRST
(F1 = fixed U(0.28, 0.38), d95_k028_ens) up to and including the first test with a walking fall (active_falls > 0; settling falls
do not trigger), then the second ensemble THEN (L = U(0.28, 0.32), d122_t030_ens) for the remaining tests. Every test is a separate
episode from its own seeded initial state, so this equals running the guard online with the switch at the next test. All falls of the
triggering test count (the online guard would switch at the fall itself). Checks per unit: same seeds, speeds and initial states in
both sources. Writes RUN/eval/CAP/UNIT/OUT_COND_sOFF/planner_eval.json (+ finished.txt) for d79/d89/d96 reports and prints, per cell,
the switch test of each unit (12 = never). Usage (any python3 with json): d127_guard.py OUT_RUN OUT OFF FIRST_RUN FIRST THEN_RUN THEN
CAPS...
Design 128: D127_RP = shakiness threshold (default empty = off): the switch test is the first test with a walking fall OR with a
roll-pitch rate RMS (protocol quality roll_pitch_rate_rms) above D127_RP; that test is still walked by FIRST.
Design 134 (stage II execution fix): D96_CONDS = the conditions to build (default "n0" = both, unchanged); the held-out nuisance runs
test condition n only."""
import json
import os
import math
import sys
from pathlib import Path

UNITS = [int(x) for x in os.environ.get("D127_UNITS", "0 1 2 3 4 5").split()]  # design 140: D127_UNITS (default all 6)
RP = float(os.environ["D127_RP"]) if os.environ.get("D127_RP") else None  # design 128


def load(run, cap, u, name, c, off):
    return json.loads((Path(run) / "eval" / cap / str(u) / f"{name}_{c}_s{off}" / "planner_eval.json").read_text())


def combine(a, b):
    ra, rb = a["rows"], b["rows"]
    assert len(ra) == len(rb) == 12, (len(ra), len(rb))
    for x, y in zip(ra, rb):
        assert (x["planner_seed"], x["speed"]) == (y["planner_seed"], y["speed"]), (x["planner_seed"], y["planner_seed"])
        assert all(math.isclose(p, q, abs_tol=1e-5) for p, q in zip(x["initial"], y["initial"]))
    rp = a["protocol"]["quality"]["roll_pitch_rate_rms"]
    assert len(rp) == len(ra)
    k = next((i for i, r in enumerate(ra) if r["active_falls"] > 0 or (RP is not None and rp[i] > RP)), len(ra))  # design 128: or shaky
    src = [0] * (k + 1) + [1] * (len(ra) - k - 1) if k < len(ra) else [0] * len(ra)
    out = json.loads(json.dumps(a))
    out["rows"] = [(ra if s == 0 else rb)[i] for i, s in enumerate(src)]
    qa, qb = a["protocol"]["quality"], b["protocol"]["quality"]
    q = {}
    for key in qa:
        if isinstance(qa[key], list) and len(qa[key]) == len(ra):
            assert len(qb[key]) == len(rb), key
            q[key] = [(qa if s == 0 else qb)[key][i] for i, s in enumerate(src)]
        else:
            q[key] = qa[key]
    out["protocol"]["quality"] = q
    out["protocol"]["guard_d127"] = dict(first=a["protocol"].get("ensemble"), then=b["protocol"].get("ensemble"), switch_after_test=k,
                                         source=src, rp_threshold=RP,
                                         trigger=None if k == len(ra) else ("fall" if ra[k]["active_falls"] > 0 else "shaky"))
    out["arm"] = "d127_guard"
    return out, k


def main():
    run, name, off, fr, first, tr, then = sys.argv[1:8]
    caps = sys.argv[8:]
    print(f"shakiness threshold (design 128): {RP if RP is not None else 'off'}")
    print("|상한 · 조건|단위별 바꾼 시험 (12 = 안 바꿈; s = 흔들림 신호)|G 낙상 (F1 몫 + L 몫)|")
    print("|---|---|---:|")
    for cap in caps:
        for c in os.environ.get("D96_CONDS", "") or "n0":  # design 134: held-out runs test n only
            ks, fa, fb = [], 0, 0
            for u in UNITS:
                a, b = load(fr, cap, u, first, c, off), load(tr, cap, u, then, c, off)
                assert abs(a["actual_alpha"] - float(cap)) < 1e-9 and abs(b["actual_alpha"] - float(cap)) < 1e-9
                g, k = combine(a, b)
                ks.append(f"{k}{'s' if g['protocol']['guard_d127']['trigger'] == 'shaky' else ''}")
                fa += sum(r["active_falls"] for r, s in zip(g["rows"], g["protocol"]["guard_d127"]["source"]) if s == 0)
                fb += sum(r["active_falls"] for r, s in zip(g["rows"], g["protocol"]["guard_d127"]["source"]) if s == 1)
                d = Path(run) / "eval" / cap / str(u) / f"{name}_{c}_s{off}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "planner_eval.json").write_text(json.dumps(g) + "\n")
                (d / "finished.txt").write_text(f"d127_guard {first} -> {then}\n")
            print(f"|{cap} · {c}|{' '.join(str(k) for k in ks)}|{fa + fb} ({fa} + {fb})|")


if __name__ == "__main__":
    main()
