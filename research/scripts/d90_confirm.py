"""Design 90 confirmation (offline): cap size from shortened logs on the held-out sessions of designs 85-89.
Short: the first TI = 8 walking s of each of the 6 identification walks (3 logs x 2 speeds) and the first TO = 15 walking s of each
of the 6 offset walks (cap 0.48); class from the design-72 rule over the shortened walks; corrected size c; range U(c-0.02, c+0.08).
Full: every walk whole (30 s), range U(c, c+0.10) (designs 85-89), checked against the recorded identification.json.
Usage (simdist image): d90_confirm.py SCORES.npz RESULTS_DIR|dev OUT.json   (RESULTS_DIR = research/results)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import KNOWN, Scores  # noqa: E402

TI, TO, DOWN, WIDTH = 8, 15, 0.02, 0.10
HELD = {0.43: ("d85_end_to_end_cap43", 9000), 0.31: ("d86_end_to_end_cap31", 9200), 0.33: ("d87_end_to_end_cap33", 9400),
        0.35: ("d88_end_to_end_cap35", 9600), 0.36: ("d89_end_to_end_cap36", 9800)}
DEV = {0.37: (None, 8800)}
ARMS = {"full": (None, None, 0.0, 0.10), "short": (TI, TO, DOWN, WIDTH), "short5": (5, 15, 0.04, 0.12), "short5_10": (5, 10, 0.04, 0.12)}


def inside(c, true, down, width):
    return bool(c - down - 1e-6 <= true <= c - down + width + 1e-6)


def main():
    Z, dev, out = Scores(sys.argv[1]), sys.argv[2] == "dev", Path(sys.argv[3])
    rows = []
    for true, (folder, base) in (DEV if dev else HELD).items():
        ref = None if dev else json.loads((Path(sys.argv[2]) / folder / "identification.json").read_text())
        for cond, b in (("n", base), ("0", base + 100)):
            for k in (1, 2, 3):
                tests = [f"cap{round(true * 100):02d}_{cond}_{b + 10 * k + j}" for j in (1, 2, 3)]
                offs = [f"cap{round(KNOWN * 100)}_{cond}_{b + 40 + 10 * k + j}" for j in (1, 2, 3)]
                row = dict(true=true, cond=cond, k=k)
                for arm, (ti, to, down, width) in ARMS.items():
                    ft, fo = Z.falls(tests, ti), Z.falls(offs, to)
                    a = dict(falls_ident=ft[0], falls_offset=fo[0], settling=ft[1] + fo[1], walk_s=ft[2] + fo[2])
                    for rep in "AB":
                        c, raw, off = Z.corrected(tests, offs, ti, to, rep)
                        cl, n, und = Z.decide(tests if arm != "full" else tests[:1], ti, rep)
                        a[rep] = dict(c=c, raw=raw, offset=off, err=round(c - true, 2), cls=cl, ticks=n, undecided=und,
                                      covered=inside(c, true, down, width))
                        if arm == "full" and ref is not None:
                            q = ref[f"{cond}{k}"][rep]
                            assert q["corrected"] == c and q["cls"] == cl, (true, cond, k, rep, q, c, cl)
                    row[arm] = a
                rows.append(row)
    print("| 참 상한 | 세션 | 전체 c (오차) | 짧은 c (오차) | 짧은 범위 | 포함 | 종류 | 낙상 전체 (식별+오프셋) | 낙상 짧게 |")
    print("|---|---|---:|---:|---|---|---|---:|---:|")
    for r in rows:
        f, s = r["full"], r["short"]
        a, b = f["A"], s["A"]
        print(f"| {r['true']:.2f} | {r['cond']}{r['k']} | {a['c']:.2f} ({a['err']:+.2f}) | {b['c']:.2f} ({b['err']:+.2f}) | "
              f"U({b['c'] - DOWN:.2f}, {b['c'] - DOWN + WIDTH:.2f}) | {'예' if b['covered'] else '아니오'} | {b['cls']} | "
              f"{f['falls_ident']}+{f['falls_offset']} | {s['falls_ident']}+{s['falls_offset']} |")
    res = {}
    for arm in ARMS:
        for rep in "AB":
            q = {}
            for c in "n0":
                R = [r for r in rows if r["cond"] == c]
                e = np.array([r[arm][rep]["err"] for r in R])
                q[c] = dict(covered=sum(r[arm][rep]["covered"] for r in R), n=len(R), cls_ok=sum(r[arm][rep]["cls"] == "cap" for r in R),
                            mean=float(e.mean()), sd=float(e.std(ddof=1)), lo=float(e.min()), hi=float(e.max()),
                            falls=float(np.mean([r[arm]["falls_ident"] + r[arm]["falls_offset"] for r in R])),
                            settling=float(np.mean([r[arm]["settling"] for r in R])), walk_s=float(np.mean([r[arm]["walk_s"] for r in R])))
            res[f"{arm}_{rep}"] = q
            print(f"{arm:10s} {rep} " + " | ".join(f"{c}: 종류 {v['cls_ok']}/{v['n']} 포함 {v['covered']}/{v['n']} 오차 {v['mean']:+.3f} sd {v['sd']:.3f} "
                  f"[{v['lo']:+.2f}, {v['hi']:+.2f}] 낙상 {v['falls']:.1f} (안정화 {v['settling']:.1f}) 걷기 {v['walk_s']:.0f}s" for c, v in q.items()))
    q, f = res["short_A"], res["full_A"]
    S1 = all(v["cls_ok"] == v["n"] for v in q.values())
    percap = {t: sum(r["short"]["A"]["covered"] for r in rows if r["true"] == t) for t in sorted({r["true"] for r in rows})}
    S2 = sum(v["covered"] for v in q.values()) >= 0.9 * len(rows) - 1e-9 and all(v >= 5 for v in percap.values())
    ratio = {c: q[c]["falls"] / f[c]["falls"] for c in "n0"}
    S3 = all(v <= 0.4 for v in ratio.values())
    print(f"S1 종류 {S1} | S2 범위 포함 {S2} ({sum(v['covered'] for v in q.values())}/{len(rows)}, 상한마다 {percap}) | S3 낙상 비 "
          f"n {ratio['n']:.2f}, 0 {ratio['0']:.2f} {S3} | 통과 {S1 and S2 and S3}")
    out.write_text(json.dumps(dict(rows=rows, summary=res, S1=S1, S2=bool(S2), per_cap={str(k): v for k, v in percap.items()}, S3=S3, ratio=ratio, passed=bool(S1 and S2 and S3)), indent=1) + "\n")


if __name__ == "__main__":
    main()
