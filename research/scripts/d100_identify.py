"""Design 100 identification: d99_identify.py with the size reading READ chosen in stage A (argmin, or lb<tau>: the lowest cap
whose summed residual is within a factor 1 + tau of the minimum), used for the identification and the offset logs alike.
Usage (simdist image): d100_identify.py SCORES.npz OUT.json TRUE BASE_N BASE_0 NSESS_N NSESS_0 NI TI NO TO KNOWN IPRE OPRE READ
Design 99 identification: d97_identify.py with the log plan chosen in stage A. Per session NI identification logs
IPRE{CC}_{cond}_{b + 10 k + j} (TI walking s per speed) and NO offset logs OPRE{KK}_{cond}_{b + 100 + 10 k + j} at the known cap
KNOWN (TO s per speed); IPRE = pcap (student-walked), OPRE = pcap (student) or cap (planner). Size c = raw - (offset - KNOWN), the
design-90 calculation; range U(lo, lo + 0.10), lo = max(c - 0.02, 0.28). Output keys as d97_identify.py (read by d96_report.py).
Usage (simdist image): d99_identify.py SCORES.npz OUT.json TRUE BASE_N BASE_0 NSESS_N NSESS_0 NI TI NO TO KNOWN IPRE OPRE
Design 132: the class of the identification set comes from d90_lib.Scores.decide_first (per-log vote when D132_VOTE is set, else
decide unchanged); with the vote each replicate also stores "faults" (single-log faults of the set).
Design 140: D140_LAZY=1 (default off) allows a session without its offset logs (they are walked only when the session needs a size:
a first-set cap or ALL without a leg decision); its size is then the raw read (offset 0) and the session is marked "offset_missing"."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import d90_lib  # noqa: E402
from d90_lib import Scores  # noqa: E402

DOWN, WIDTH, FLOOR = 0.02, 0.10, 0.28
LAZY = __import__("os").environ.get("D140_LAZY", "") == "1"  # design 140


def read(Z, names, T, rep, tau):
    J = sum(Z.z[f"{n}/{s}/{rep}/fine"][Z.ticks(n, s, T)].sum(0) for n in names for s in ("s03", "s06"))
    i = int(np.argmin(J)) if tau is None else int(np.nonzero(J <= J.min() * (1 + tau))[0][0])
    return float(Z.caps[i])


def main():
    Z, out, true = Scores(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    nsess = dict(n=int(sys.argv[6]), **{"0": int(sys.argv[7])})
    NI, TI, NO, TO = int(sys.argv[8]), float(sys.argv[9]), int(sys.argv[10]), float(sys.argv[11])
    known, ipre, opre = float(sys.argv[12]), sys.argv[13], sys.argv[14]
    tau = None if sys.argv[15] == "argmin" else float(sys.argv[15][2:])
    res = {}
    for cond, b in (("n", int(sys.argv[4])), ("0", int(sys.argv[5]))):
        for k in range(1, nsess[cond] + 1):
            tests = [f"{ipre}{round(true * 100):02d}_{cond}_{b + 10 * k + j}" for j in range(1, NI + 1)]
            offs = [f"{opre}{round(known * 100):02d}_{cond}_{b + 100 + 10 * k + j}" for j in range(1, NO + 1)]
            s = dict(cond=cond, true=true, known=known, read=sys.argv[15], ident_logs=tests, offset_logs=offs)
            have_off = all(n in Z.logs for n in offs)
            if not have_off:  # design 140
                assert LAZY and not any(n in Z.logs for n in offs), offs
                s["offset_missing"] = True
            for rep in "AB":
                raw = read(Z, tests, TI, rep, tau)
                off = round(read(Z, offs, TO, rep, tau) - known, 2) if have_off else 0.0
                c = round(raw - off, 2)
                cl, n, und = Z.decide_first(tests, TI, rep)  # = Z.decide unless D132_VOTE is set (design 132)
                lo = round(max(c - DOWN, FLOOR), 2)
                s[rep] = dict(c=c, raw=raw, offset=off, err=round(c - true, 2), cls=cl, ticks=n, undecided=und, lo=lo,
                              lo_nofloor=round(c - DOWN, 2), covered=bool(lo - 1e-6 <= true <= lo + WIDTH + 1e-6))
                if d90_lib.VOTE:  # design 132: single-log faults of the first set
                    s[rep]["faults"] = Z.faults(tests, TI, rep)
            ft, fo = Z.falls(tests, TI), (Z.falls(offs, TO) if have_off else (0, 0, 0.0))
            s.update(falls_ident=ft[0], falls_offset=fo[0], settling=ft[1] + fo[1], walk_s=ft[2] + fo[2])
            if s["A"]["cls"] == "cap":
                s["lo"] = s["A"]["lo"]
            res[f"{cond}{k}"] = s
            a, bb = s["A"], s["B"]
            print(f"{true:.2f} {cond}{k} class {a['cls']} c {a['c']:.2f} (raw {a['raw']:.2f} off {a['offset']:+.2f} err {a['err']:+.2f}) range U({a['lo']:.2f}, "
                  f"{a['lo'] + WIDTH:.2f}) no floor {a['lo_nofloor']:.2f} covered {a['covered']} | B {bb['cls']} c {bb['c']:.2f} covered {bb['covered']} | "
                  f"falls {ft[0]}+{fo[0]} settling {s['settling']} walk {s['walk_s']:.0f}s")
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
