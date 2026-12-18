"""Design 97 identification: d94_identify.py with more and shorter walks. Per session NI identification logs (TI walking s per speed)
and NO offset logs at cap 0.48 (TO s per speed); identification logs NAME_{b + 10 k + j}, offset logs cap48_{cond}_{b + 100 + 10 k + j},
j = 1..NI (NO). Size from the design-90 calculation, range U(lo, lo + 0.10), lo = max(c - 0.02, 0.28).
Usage (simdist image): d97_identify.py SCORES.npz OUT.json TRUE BASE_N BASE_0 NSESS_N NSESS_0 NI TI NO TO"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import KNOWN, Scores  # noqa: E402

DOWN, WIDTH, FLOOR = 0.02, 0.10, 0.28


def main():
    Z, out, true = Scores(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    nsess = dict(n=int(sys.argv[6]), **{"0": int(sys.argv[7])})
    NI, TI, NO, TO = int(sys.argv[8]), float(sys.argv[9]), int(sys.argv[10]), float(sys.argv[11])
    res = {}
    for cond, b in (("n", int(sys.argv[4])), ("0", int(sys.argv[5]))):
        for k in range(1, nsess[cond] + 1):
            tests = [f"cap{round(true * 100):02d}_{cond}_{b + 10 * k + j}" for j in range(1, NI + 1)]
            offs = [f"cap{round(KNOWN * 100)}_{cond}_{b + 100 + 10 * k + j}" for j in range(1, NO + 1)]
            s = dict(cond=cond, true=true)
            for rep in "AB":
                c, raw, off = Z.corrected(tests, offs, TI, TO, rep)
                cl, n, und = Z.decide(tests, TI, rep)
                lo = round(max(c - DOWN, FLOOR), 2)
                s[rep] = dict(c=c, raw=raw, offset=off, err=round(c - true, 2), cls=cl, ticks=n, undecided=und, lo=lo,
                              lo_nofloor=round(c - DOWN, 2), covered=bool(lo - 1e-6 <= true <= lo + WIDTH + 1e-6))
            ft, fo = Z.falls(tests, TI), Z.falls(offs, TO)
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
