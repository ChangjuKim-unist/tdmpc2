"""Design 78: two-stage joint-residual identification (registered after design 77 rule 2).
Stage 1 (class, unchanged): design-72 sequential rule with the design-71 hypotheses; gives the class (none, cap, ALL, FR, FL,
RR, RL) about 3 s into walking.
Stage 2 (size, new): inside the decided class, the size minimizing J over every scored tick of the identification log
(0.3 then 0.6 m/s, about 60 s), on the coarse grid (design 71) and on a fine grid (cap 0.20..0.95 step 0.01, K_p 0..1 step
0.05); a 95 % interval from a block bootstrap (blocks of 250 scored ticks, 400 resamples, seed 0) of the fine-grid argmin.
Joint model: the design-77 main calibration (nominal + cap 0.4 from design 75, all-joint K_p 0.75 from design 74), per
replicate (A, B) and condition (n, 0). Test logs: this design's collection (seeds 84xx with the design-66 nuisances, 85xx
without): nominal, cap37 (cap 0.37), cap43 (0.43), legFL15 (FL K_p 0.15), legRR35 (RR K_p 0.35), all45 (all-joint K_p 0.45).
Usage: d78_identify.py C74 C75 OUT.json TEST_LOGDIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_pilot as D  # noqa: E402
import d72_identify as Q  # noqa: E402
import d75_identify as E  # noqa: E402
import d77_identify as M  # noqa: E402

TRUTH = {"nominal": ("none", None), "cap37": ("cap", 0.37), "cap43": ("cap", 0.43), "legFL15": ("FL", 0.15),
         "legRR35": ("RR", 0.35), "all45": ("ALL", 0.45)}
NEIGHBOURS = {"cap37": ("cap0.35", "cap0.40"), "cap43": ("cap0.40", "cap0.45"), "legFL15": ("FL0.00", "FL0.25"),
              "legRR35": ("RR0.25", "RR0.50"), "all45": ("ALL0.35", "ALL0.50")}
STRONG = ("cap37", "legFL15")
TOL = {"cap": 0.06, "K": 0.15}
BLOCK, BOOT = 250, 400


def fine(cls):
    if cls == "cap":
        return [(f"cap{c:.2f}", np.ones(12), float(c)) for c in np.round(np.arange(0.20, 0.951, 0.01), 2)]
    ks = np.round(np.arange(0.0, 1.001, 0.05), 2)
    if cls == "ALL":
        return [(f"ALL{k:.2f}", np.full(12, k), 1.0) for k in ks]
    i, H = D.LEGS.index(cls), []
    for k in ks:
        s = np.ones(12)
        s[3 * i:3 * i + 3] = k
        H.append((f"{cls}{k:.2f}", s, 1.0))
    return H


def size_of(name, cls):
    return float(name[3:]) if cls in ("cap", "ALL") else float(name[2:])


def block_J(W, S, H, recs):
    names = [h[0] for h in H]
    rows = []
    for sp, (p, a, idx), ep in recs:
        for s in range(0, len(idx), BLOCK):
            ii = idx[s:s + BLOCK]
            if len(ii) < BLOCK // 2:
                continue
            J = D.scores((p, a, ii), W, S, H)
            rows.append([J[n] for n in names])
    return names, np.asarray(rows)


def stage2(W, S, recs, cls):
    coarse = [h for h in D.hypotheses() if Q.cls(h[0]) == cls]
    cn, cJ = block_J(W, S, coarse, recs)
    fn, fJ = block_J(W, S, fine(cls), recs)
    est = fn[int(np.argmin(fJ.sum(0)))]
    rng = np.random.default_rng(0)
    boots = [size_of(fn[int(np.argmin(fJ[rng.integers(0, len(fJ), len(fJ))].sum(0)))], cls) for _ in range(BOOT)]
    return dict(coarse=cn[int(np.argmin(cJ.sum(0)))], fine=est, size=size_of(est, cls),
                lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)), blocks=len(fJ))


def main():
    c74, c75, out, tdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    H = D.hypotheses()
    logs = [(n, c, recs, M.logs_falls(tdir / n)) for n, c, recs in E.test_logs([tdir])]
    res = {}
    for rep in ("A", "B"):
        Mo = {c: M.models(c74, c75, c, rep)["main"] for c in "n0"}
        rows = {}
        for name, cond, recs, fl in logs:
            kind = name.split("_")[0]
            tcls, tsize = TRUTH[kind]
            W, S = Mo[cond]
            r = Q.sequential(W, S, H, recs)
            cls = Q.cls(r["decision"])
            r.update(kind=kind, cond=cond, falls_log=fl, cls=cls, class_ok=cls == tcls,
                     wrong=bool(cls != "none" and cls != tcls), false_accept=bool(tcls == "none" and cls != "none"))
            if cls != "none":
                r.update(stage2(W, S, recs, cls))
                if r["class_ok"]:
                    tol = TOL["cap"] if cls == "cap" else TOL["K"]
                    r.update(err=r["size"] - tsize, within=bool(abs(r["size"] - tsize) <= tol),
                             covered=bool(r["lo"] - 1e-9 <= tsize <= r["hi"] + 1e-9),
                             neighbour=bool(r["coarse"] in NEIGHBOURS[kind]))
            rows[name] = r
            print(f"{rep} {name:16s} {r['decision']:8s} ticks {r['ticks']:5d} | coarse {r.get('coarse')} fine {r.get('fine')} "
                  f"[{r.get('lo')}, {r.get('hi')}] err {r.get('err')}", flush=True)
        faults = [r for r in rows.values() if r["kind"] != "nominal"]
        good = [r for r in faults if r["class_ok"]]
        E1 = not any(r["false_accept"] or r["wrong"] for r in rows.values())
        E2 = all(r["class_ok"] and r.get("neighbour") and not r["undecided"] for r in faults if r["kind"] in STRONG)
        within = sum(r["within"] for r in good) / max(len(good), 1)
        cover = sum(r["covered"] for r in good) / max(len(good), 1)
        E3 = bool(within >= 0.8 and cover >= 0.8)
        per = {k: dict(decisions=sorted(r["decision"] for r in rows.values() if r["kind"] == k),
                       sizes=sorted(r.get("size") for r in rows.values() if r["kind"] == k and r.get("size") is not None),
                       errors=[r.get("err") for r in rows.values() if r["kind"] == k and "err" in r]) for k in TRUTH}
        res[rep] = dict(E1=E1, E2=bool(E2), E3=E3, passed=bool(E1 and E2 and E3), within=within, cover=cover,
                        n_good=len(good), n_faults=len(faults), per_kind=per, logs=rows)
        print(f"replicate {rep}: passed {res[rep]['passed']} E1 {E1} E2 {bool(E2)} E3 {E3} (within {within:.2f}, cover {cover:.2f}, "
              f"{len(good)}/{len(faults)} class-correct)", flush=True)
        for k, v in per.items():
            print(f"   {k:8s} {v['decisions']} sizes {v['sizes']}", flush=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
