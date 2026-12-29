"""Design 141 (registered): rule E (sequential stop of the identification walk for ALL) on a design-140-form condition root, after the
frozen method's test stage (simdist image, run in the condition root; D140_SEED_BASE as the run).
Rule E per session without a leg decision: after first-set log k (k = 3..6) the first-k class is computed (d90_lib decide_first, the
design-132 vote 3, class setting 0.997 / 1.05 / 1e9). At the first k whose class is ALL the first set stops (logs k+1..6 are not
walked) and a single offset log (OPRE36, the first of the six) is walked; size c = round(raw_k - round(offread_1 - 0.36, 2), 2) with
raw_k the read of the k first-set logs and offread_1 the read of that offset log (design-100 read, READ lb0.002 = tau 0.002, replicate
A). Route as design 136: c > 0.30 -> ALL ensemble d135_all, else G (d128_g). Sessions whose first-k class is never ALL, and sessions
with a leg decision, keep the frozen method unchanged (no rule E).
Check: for every frozen ALL session the same code with k = 6 and all six offset logs gives the frozen read c (else exit 1).
Writes early.json (per cell: applies, k, c, route, policy, identification falls / stand falls / walking seconds of the logs rule E
walks) and prints the evaluation job lines rule E needs (d140_ev_job.sh, same units and offset; the driver skips finished ones).
Design-142 options (defaults = design 141): D142_CONSEC=1 stops only at the first k (k = 4..6) whose first-(k-1) and first-k classes are
both ALL (two consecutive ALL); D142_J = number of offset logs walked (the first J of the six; default 1).
Usage: D132_VOTE=3 d141_early.py NAME OFF"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402
import d90_lib  # noqa: E402

d90_lib.ACCEPT, d90_lib.MARGIN, d90_lib.MIN_NONE = 0.997, 1.05, 1000000000
TAU, KMIN = 0.002, 3
J = int(os.environ.get("D142_J", "") or 1)  # design 142
CONSEC = os.environ.get("D142_CONSEC", "") == "1"  # design 142


def read(Z, names, T, rep="A", tau=TAU):
    """d100_identify.read with tau (the design-132 lb read)."""
    Jm = sum(Z.z[f"{n}/{s}/{rep}/fine"][Z.ticks(n, s, T)].sum(0) for n in names for s in ("s03", "s06"))
    return float(Z.caps[int(np.nonzero(Jm <= Jm.min() * (1 + tau))[0][0])])


def size(Z, first, offs):
    return round(read(Z, first, L.TI) - round(read(Z, offs, L.TI) - L.KNOWN, 2), 2)


def main():
    name, off = sys.argv[1], int(sys.argv[2])
    assert d90_lib.VOTE == 3, "D132_VOTE=3 needed"
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    Z = d90_lib.Scores("scores.npz")
    sess = json.loads(Path("sessions.json").read_text(encoding="utf-8"))
    out, jobs = {}, []
    print(f"## 규칙 E · 조건 {name}")
    print("|칸|다리 판정|규칙 E|멈춘 로그 k|c (얼린 c)|경로 (얼린 경로)|식별 걷기 낙상 (얼린 방법 식별 낙상은 cells.json)|")
    print("|---|---|---|---:|---|---|---:|")
    frozen = json.loads(Path("method_routes.json").read_text(encoding="utf-8"))
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        cap = L.cap_of(true, kp)
        ident = json.loads(Path(f"identification_{cell}.json").read_text())
        key, s = next(iter(ident.items()))
        leg = sess[f"identification_{cell} · {key}"]
        first, second, offs = L.names(i, letter, f)
        assert s["ident_logs"] == first, cell
        if s["A"]["cls"] == "ALL" and leg is None:  # check against the frozen identification
            c6 = size(Z, first, offs)
            assert abs(c6 - s["A"]["c"]) < 1e-9, (cell, c6, s["A"]["c"])
        if leg is not None:
            k = None
        elif CONSEC:  # design 142: two consecutive ALL (first k-1 and first k logs, k-1 >= KMIN)
            cl = {k: Z.decide_first(first[:k], L.TI, "A")[0] for k in range(KMIN, L.NI + 1)}
            k = next((k for k in range(KMIN + 1, L.NI + 1) if cl[k - 1] == "ALL" and cl[k] == "ALL"), None)
        else:
            k = next((k for k in range(KMIN, L.NI + 1) if Z.decide_first(first[:k], L.TI, "A")[0] == "ALL"), None)
        if k is None:
            out[cell] = dict(applies=False)
            print(f"|{cell}|{leg or '–'}|아님|–|–|{frozen[cell]['route']}|–|")
            continue
        assert all(n in Z.logs for n in offs[:J]), (cell, offs[:J])
        c = size(Z, first[:k], offs[:J])
        route = "allens" if c > 0.30 + 1e-9 else "guard"
        fa, fo = Z.falls(first[:k], L.TI), Z.falls(offs[:J], L.TI)
        if route == "allens":
            pol = "%s_ens" % L.ALLENS[0]
            jobs += L.ev("s", f"{cell}-{pol}", L.members(*L.ALLENS), letter, cap, kp, off)
        else:
            pol = "d128_g_ens"
            jobs += L.ev("s", f"{cell}-{L.F1[0]}_ens", L.members(*L.F1), letter, cap, kp, off) + \
                L.ev("s", f"{cell}-{L.LL[0]}_ens", L.members(*L.LL), letter, cap, kp, off)
        out[cell] = dict(applies=True, k=k, c=c, route=route, policy=pol, cap="%.2f" % cap, ident_falls=int(fa[0] + fo[0]),
                         ident_settling=int(fa[1] + fo[1]), decision_s=float(fa[2] + fo[2]), walked=dict(first=k, second=0, offset=J))
        print(f"|{cell}|–|예|{k}|{c:.2f} ({s['A']['c']:.2f})|{route} ({frozen[cell]['route']})|{fa[0] + fo[0]}|")
    Path("early.json").write_text(json.dumps(out, indent=1) + "\n")
    Path("evals_early.txt").write_text("".join(x + "\n" for x in jobs))
    if CONSEC or J != 1:
        print(f"\noptions: two consecutive ALL {CONSEC}, offset logs J {J}")
    print(f"\nRULE E applies {sum(v['applies'] for v in out.values())} of {len(out)}; evaluation lines {len(jobs)}")


if __name__ == "__main__":
    main()
