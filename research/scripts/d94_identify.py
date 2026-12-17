"""Design 94 identification: the design-90 short procedure on fresh, really short logs (8 s identification walks, 15 s offset walks at
cap 0.48), with a floor on the retraining range: lo = max(c - 0.02, FLOOR), range U(lo, lo + 0.10).
Usage (simdist image): d94_identify.py SCORES.npz OUT.json TRUE BASE_N BASE_0 NSESS [NSESS_0]   (NSESS_0: clean sessions, default NSESS)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import KNOWN, Scores  # noqa: E402

TI, TO, DOWN, WIDTH, FLOOR = 8, 15, 0.02, 0.10, 0.28


def main():
    Z, out, true = Scores(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    res = {}
    nsess = dict(n=int(sys.argv[6]))
    nsess["0"] = int(sys.argv[7]) if len(sys.argv) > 7 else nsess["n"]
    for cond, b in (("n", int(sys.argv[4])), ("0", int(sys.argv[5]))):
        for k in range(1, nsess[cond] + 1):
            tests = [f"cap{round(true * 100):02d}_{cond}_{b + 10 * k + j}" for j in (1, 2, 3)]
            offs = [f"cap{round(KNOWN * 100)}_{cond}_{b + 100 + 10 * k + j}" for j in (1, 2, 3)]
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
            print(f"{cond}{k} class {a['cls']} c {a['c']:.2f} (raw {a['raw']:.2f} off {a['offset']:+.2f} err {a['err']:+.2f}) range U({a['lo']:.2f}, {a['lo'] + WIDTH:.2f}) "
                  f"no floor {a['lo_nofloor']:.2f} covered {a['covered']} | B {bb['cls']} c {bb['c']:.2f} covered {bb['covered']} | falls {ft[0]}+{fo[0]} settling {s['settling']} walk {s['walk_s']:.0f}s")
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
