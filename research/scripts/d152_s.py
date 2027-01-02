"""Design 152 (registered): the single sequential test S on a condition root where the reference method already ran (stage A: gpu1
td/d152/a/c_X = hard-link copy of td/d151/a/c_X, dev 0 n h1 h2 d1 d2, evaluation offset 140000; stage B: td/d152/c_X, test t1 t2 t3 t4
h3, fresh seeds, offset 152000). simdist image, run in the root with D130_DROP06=/run/drop06.txt, D132_VOTE=3, D136_ALL_ENS=1.
Reference (D152_REF): G = method v3 (frozen d140 + rule E' + G: gs.json arm G, walker trigger gs_trig.json) or FS = method v4 (v3 + the
fall trigger: fs.json arm "G", fs_trig.json). D152_OFF = evaluation offset.
S per session, over R's first-set logs in order (s03 then s06 of each log; blocks of 25 scored rows = the leg line's blocks):
  leg line: unchanged (rule D on model L: the reference trigger file's leg_block);
  walker: unchanged (the reference's W switch: block and log j of the trigger file);
  stop rule: model A (scores.npz replicate A, the 34 coarse hypotheses), cumulative residual J_h over the rows so far, family evidence
    E_f = min over the family's hypotheses of log(J_h / J_none) for f = none, cap, ALL (E_none = 0); the leader is the family with the
    lowest E; S decides at the first block where the leader's margin exp(E_second - E_leader) >= A = 1.015 and the session's walking time
    so far >= N = 19.5 s (the end of log 1). A and N were chosen on the dev replay (commit bf525cc) before the design-151 verdict.
  The first of the three events (block order; ties: leg line, then walker, then stop rule) sets the path:
    leg line -> the reference's leg path (record copied); walker -> the reference's W path (record copied);
    stop rule none -> route none; R walks the whole first set (as the frozen none path);
    stop rule cap -> the frozen cap size path: the whole first set, the second set (slot s03) and the six offset logs,
      c = round(read(first + second) - round(read(offsets) - 0.36, 2), 2), lo = round(max(c - 0.02, 0.28), 2), range [lo, lo + 0.10];
      route cap (range policy) if c > 0.30, else guard;
    stop rule ALL -> R finishes the current log k, then walks offset logs 1-2; c = round(read(logs 1..k) - round(read(offsets 1-2) -
      0.36, 2), 2); route allens if c > 0.30, else guard;
    no event in the first set -> guard if the leader is a fault family that beats none by A (exp(-E_leader) >= A), else none.
  read = the design-132 lb read (d144_tw.read, replicate A fine, tau 0.002, 10 s ticks). Identification walking falls, stand-interval
  falls and walking seconds = d90_lib Scores.falls over the logs S walks (second set: slot s03 only; DROP06 holds every second-set log).
  R logs S needs that are not in logs/ (second set, offsets) are walked into logs_s (the names and seeds the frozen method uses, walker
  R = d95_k028, re-stand) and scored with the condition's R calibration (fcal -> scores_s.npz).
  Policies: none d119_k099_ens, cap the range ensemble of lo (ranges_s.txt), guard d128_g_ens (d127_guard composite of d95_k028_ens and
  d122_t030_ens), allens d135_all_ens; evaluated on the same test episodes when not in eval/ yet.
Modes:
  need NAME     s_dec.json (S's event per cell); prints "logs_s 1 JOB" for the R logs S needs that are not finished in logs/ or logs_s/.
  los NAME      after those logs are scored: prints the lo of every S cap route.
  plan NAME     s_plan.json (S per cell without test falls) and evals_s.txt (the evaluation lines S needs; ranges from ranges_s.txt).
  guards NAME   "CELL CAP" for S guard routes whose composite is not in eval/ yet (d127_guard input).
  cells NAME    checks and s.json (arms REF and S with test falls).
  repro NAME LOG  scores_s_repro.npz (LOG scored again with fcal) equals scores.npz on LOG (integers exactly, floats rtol 1e-6).
  stagea ROOT / stageb ROOT   pooled criteria, tables and a VERDICT line (D152_CONDS, default dev / test conditions)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402
import d90_lib  # noqa: E402
from d90_lib import cls  # noqa: E402
from d144_tw import PHYSX, RANK, falls3, read  # noqa: E402

A_STOP, N_WALK, BLOCK = 1.015, 19.5, 25
F3 = ("none", "cap", "ALL")
REF = os.environ.get("D152_REF", "") or "G"
assert REF in ("G", "FS"), REF
TRIG, REFJ = {"G": ("gs_trig.json", "gs.json"), "FS": ("fs_trig.json", "fs.json")}[REF]
OFF = os.environ.get("D152_OFF", "") or "140000"
SDIR, SSC = "logs_s", "scores_s.npz"
WALKER_R = L.members("d95_k028", 4, 1)
POL = {"none": "%s_ens" % L.NOMINAL[0], "allens": "%s_ens" % L.ALLENS[0], "guard": "d128_g_ens"}
FAMS = (("none", "고장 없음"), ("pcap", "상한"), ("leg", "다리 K_p 0"), ("pall", "ALL K_p"))
KEYS = ("route", "policy", "c", "ident_falls", "ident_settling", "decision_s", "outcome")


def jload(p, default=None):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else default


def cells_of(name):
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        first, second, offs = L.names(i, letter, f)
        yield i, letter, nui, f, cell, true, kp, first, second, offs


def all_second(name):
    return {n for *_, first, second, offs in cells_of(name) for n in second}


def scores(name):
    from d110_handover import merged
    d90_lib.DROP06 = set(d90_lib.DROP06) | all_second(name)  # second-set logs: slot s03 only (as the frozen confirmation walk)
    return merged(",".join(p for p in ("scores.npz", SSC) if Path(p).is_file()))


def series(Z, first):
    """Per block end over the first-set logs: family evidence (blocks x 3), walking seconds, (log index, slot, last tick)."""
    fam = np.array([cls(h) for h in Z.names])
    idx = [np.nonzero(fam == f)[0] for f in F3]
    none = Z.names.index("none")
    cum, rows, w, pos, wb = np.zeros(len(Z.names)), [], [], [], 0
    for k, n in enumerate(first):
        for sp in ("s03", "s06"):
            X, t, W = Z.z[f"{n}/{sp}/A/coarse"], Z.z[f"{n}/{sp}/tick"], Z.z[f"{n}/{sp}/walk"]
            for i in range(0, len(X), BLOCK):
                cum = cum + X[i:i + BLOCK].sum(0, dtype=np.float64)
                tt = int(t[min(i + BLOCK, len(X)) - 1])
                rows.append(cum.copy()); w.append((wb + int(W[tt])) / 50); pos.append((k, sp, tt))
            wb += int(W[-1])
    J = np.array(rows)
    E = np.log(J / J[:, [none]])
    return np.stack([E[:, ix].min(1) for ix in idx], 1), np.array(w), pos


def stop_rule(FE, w):
    """(block, family) of the first stop, or (None, end family): end family = the leading fault family if it beats none by A, else none."""
    o = np.argsort(FE, 1)
    ar = np.arange(len(FE))
    mg = np.exp(FE[ar, o[:, 1]] - FE[ar, o[:, 0]])
    hit = np.nonzero((mg >= A_STOP) & (w >= N_WALK))[0]
    if len(hit):
        i = int(hit[0])
        return i, F3[o[i, 0]]
    b = int(o[-1, 0])
    return None, (F3[b] if b != 0 and math.exp(FE[-1, 0] - FE[-1, b]) >= A_STOP else "none")


def decide(Z, trig, cell, first):
    """S's event of one session: dict(event=leg|W|S|end, fam, block, k)."""
    FE, w, pos = series(Z, first)
    i_s, fam = stop_rule(FE, w)
    t = trig[cell]
    ev = []
    if t.get("leg_block") is not None:
        ev.append((int(t["leg_block"]), 0, "leg"))
    if t.get("j"):
        ev.append((int(t["block"]), 1, "W"))
    if i_s is not None:
        ev.append((i_s, 2, "S"))
    if not ev:
        return dict(event="end", fam=fam, block=None, k=None, t=None)
    blk, _, e = min(ev)
    return dict(event=e, fam=fam if e == "S" else None, block=blk, k=int(pos[blk][0]), t=round(float(w[blk]), 2),
                stop_block=i_s, stop_fam=fam if i_s is not None else None)


def logs_needed(d, first, second, offs):
    """The R logs S walks for its decision (names) and the slots counted."""
    if d["event"] == "S" and d["fam"] == "cap":
        return list(first), list(second), list(offs)
    if d["event"] == "S" and d["fam"] == "ALL":
        return list(first[:d["k"] + 1]), [], list(offs[:2])
    return list(first), [], []


def need(name):
    Z = scores(name)
    trig = jload(TRIG)
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    out, jobs = {}, []
    for i_, letter_, nui_, f, cell, true, kp, first, second, offs in cells_of(name):
        d = decide(Z, trig, cell, first)
        out[cell] = d
        if d["event"] in ("leg", "W"):
            continue
        fl, sl, ol = logs_needed(d, first, second, offs)
        for n in sl:
            if not (Path("logs") / n / "finished.txt").is_file():
                jobs.append(f"{SDIR} 1 " + L.log_job(n, L.cap_of(true, kp), kp, letter, WALKER_R))
        for n in ol:
            if not (Path("logs") / n / "finished.txt").is_file():
                jobs.append(f"{SDIR} 1 " + L.log_job(n, L.KNOWN, kp, letter, WALKER_R))
    Path("s_dec.json").write_text(json.dumps(out, indent=1) + "\n")
    if jobs:
        print("\n".join(jobs))


def spath(Z, d, cell, true, first, second, offs):
    """S's own path (event S or end): route, c, lo, falls."""
    from d140_cell import outcome
    fl, sl, ol = logs_needed(d, first, second, offs)
    ft = falls3(Z, fl) + falls3(Z, sl) + falls3(Z, ol)
    c = lo = cov = None
    if d["event"] == "end":
        rt = "none" if d["fam"] == "none" else "guard"
    elif d["fam"] == "none":
        rt = "none"
    elif d["fam"] == "cap":
        c = round(read(Z, fl + sl) - round(read(Z, ol) - L.KNOWN, 2), 2)
        lo = round(max(c - 0.02, 0.28), 2)
        cov = lo - 1e-6 <= true <= lo + 0.10 + 1e-6
        rt = "cap" if c > 0.30 + 1e-9 else "guard"
    else:
        c = round(read(Z, fl) - round(read(Z, ol) - L.KNOWN, 2), 2)
        rt = "allens" if c > 0.30 + 1e-9 else "guard"
    fam = d["fam"] if d["event"] == "S" else ("end:" + d["fam"])
    oc = outcome(cell, true, rt, {"A": {"cls": d["fam"], "c": c, "covered": cov}})
    return dict(route=rt, c=c, lo=lo, ident_falls=int(ft[0]), ident_settling=int(ft[1]), decision_s=round(float(ft[2]), 2), outcome=oc,
                fam=fam, logs=len(fl) + len(sl) + len(ol))


def los(name):
    Z = scores(name)
    dec = jload("s_dec.json")
    out = set()
    for i, letter, nui, f, cell, true, kp, first, second, offs in cells_of(name):
        d = dec[cell]
        if d["event"] == "S" and d["fam"] == "cap":
            p = spath(Z, d, cell, true, first, second, offs)
            if p["route"] == "cap":
                out.add("%.2f" % p["lo"])
    for lo in sorted(out):
        print(lo)


def plan(name):
    Z = scores(name)
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    dec, ref = jload("s_dec.json"), jload(REFJ)["cells"]
    rng = {l.split()[0]: l.split()[2] for l in open("ranges_s.txt")} if Path("ranges_s.txt").is_file() else {}
    out, jobs, cnt = {}, [], {}
    for i_, letter_, nui_, f, cell, true, kp, first, second, offs in cells_of(name):
        d = dec[cell]
        r = ref[cell]["arms"]["G"]
        cap = L.cap_of(true, kp)
        if d["event"] in ("leg", "W"):
            s = dict({k: r[k] for k in KEYS}, src={"leg": "leg line", "W": "walker"}[d["event"]])
        else:
            p = spath(Z, d, cell, true, first, second, offs)
            pol = ("%s_ens" % rng["%.2f" % p["lo"]]) if p["route"] == "cap" else POL[p["route"]]
            s = dict(p, policy=pol, src="stop rule" if d["event"] == "S" else "end")
            have = all((Path("eval") / ("%.2f" % cap) / str(u) / f"{cell}-{pol}_{letter}_s{OFF}" / "planner_eval.json").is_file() for u in L.UNITS)
            if not have:
                if p["route"] == "guard":
                    for pp, spec in ((L.F1, L.members(*L.F1)), (L.LL, L.members(*L.LL))):
                        nm = f"{cell}-{pp[0]}_ens"
                        if not all((Path("eval") / ("%.2f" % cap) / str(u) / f"{nm}_{letter}_s{OFF}" / "planner_eval.json").is_file() for u in L.UNITS):
                            jobs += L.ev("s", nm, spec, letter, cap, kp, int(OFF))
                elif p["route"] == "cap":
                    jobs += L.ev("s", f"{cell}-{pol}", L.members(rng["%.2f" % p["lo"]], 4, 1), letter, cap, kp, int(OFF))
                elif p["route"] == "allens":
                    jobs += L.ev("s", f"{cell}-{pol}", L.members(*L.ALLENS), letter, cap, kp, int(OFF))
                else:
                    jobs += L.ev("s", f"{cell}-{pol}", L.members(*L.NOMINAL), letter, cap, kp, int(OFF))
        s.update(event=d["event"], block=d["block"], k=d["k"], t=d.get("t"), cap="%.2f" % cap, ref_route=r["route"], ref_j=r.get("j"))
        cnt[s["src"]] = cnt.get(s["src"], 0) + 1
        out[cell] = s
    Path("s_plan.json").write_text(json.dumps(out, indent=1) + "\n")
    Path("evals_s.txt").write_text("".join(x + "\n" for x in jobs))
    diff = sum(v["policy"] != ref[c]["arms"]["G"]["policy"] for c, v in out.items())
    print(f"S {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + f"; policy differs from {REF} {diff}; evaluation lines {len(jobs)}")


def guards(name):
    g = jload("s_plan.json")
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    for cell, v in g.items():
        if v["route"] == "guard" and not all((Path("eval") / v["cap"] / str(u) / f"{cell}-d128_g_ens_{letter}_s{OFF}" / "planner_eval.json").is_file()
                                             for u in L.UNITS):
            print(cell, v["cap"])


def checks(name):
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    dec = jload("s_dec.json")
    Z = scores(name)
    Zl = None
    bad, expect = [], {}
    from d110_handover import merged
    Zl = merged("L.npz")
    for i_, letter_, nui_, f, cell, true, kp, first, second, offs in cells_of(name):
        for n in first:  # S's blocks are the leg line's blocks: same scored rows in both score files
            for sp in ("s03", "s06"):
                if not np.array_equal(Z.z[f"{n}/{sp}/tick"], Zl.z[f"{n}/{sp}/tick"]):
                    bad.append(f"ticks of {n}/{sp} differ between scores.npz and L.npz")
        d = dec[cell]
        if d["event"] in ("leg", "W"):
            continue
        fl, sl, ol = logs_needed(d, first, second, offs)
        for n in sl + ol:
            if not (Path("logs") / n / "finished.txt").is_file():
                expect[n] = (L.cap_of(true, kp) if n in sl else L.KNOWN, L.kp_arg(kp))
        for n in fl + sl + ol:
            if f"{n}/s03/tick" not in Z.z:
                bad.append(f"log {n} not scored")
        ident = jload(f"identification_{cell}.json")
        key, v = next(iter(ident.items()))
        if v["ident_logs"] != first:
            bad.append(f"identification_{cell}.json first set differs")
        if d["event"] == "S" and d["fam"] == "cap" and v["A"]["cls"] == "cap" and "confirm_logs" in v and v["A"].get("c") is not None:
            p = spath(Z, d, cell, true, first, second, offs)
            if abs(p["c"] - v["A"]["c"]) > 1e-9:  # S's cap read must reproduce the frozen 12-log read where the frozen method walked it
                bad.append(f"{cell}: S cap read {p['c']} differs from the frozen read {v['A']['c']}")
    got = {x.name for x in Path(SDIR).iterdir()} if Path(SDIR).is_dir() else set()
    if got != set(expect):
        bad.append(f"{SDIR} differs from the registered set: extra {sorted(got - set(expect))}, missing {sorted(set(expect) - got)}")
    for n, (cap, kp) in sorted(expect.items()):
        dd = Path(SDIR) / n
        if not (dd / "finished.txt").is_file():
            bad.append(f"log {n} not finished")
            continue
        t = (dd / "truth.txt").read_text().split()
        if not (abs(float(t[0]) - cap) < 1e-9 and t[1] == kp and t[2] == (nui or "none") and t[3] == n.split("_")[-1] and t[4] == str(L.TI)
                and t[5].startswith(WALKER_R + "/") and "vary" in t and t[-1] == "restand"):
            bad.append(f"log truth {n}: {' '.join(t)}")
        for sp in ("s03", "s06"):
            if PHYSX.search((dd / sp / "run.log").read_text(errors="replace")):
                bad.append(f"PhysX GPU error in log {n}/{sp}")
    return bad, len(expect)


def cells(name):
    from d140_cell import evals
    from d141_cell import rets
    from d147_sb import arm_rec
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    bad, nexp = checks(name)
    g = jload("s_plan.json")
    ref = jload(REFJ)
    if bad:
        print("CHECK FAIL"); print("\n".join("  " + b for b in bad)); sys.exit(1)
    res = dict(cond=name, set=ref["set"], nuisance=ref["nuisance"], letter=letter, ref=REF, cells={})
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        c = ref["cells"][cell]
        v = g[cell]
        arms = {"REF": c["arms"]["G"]}
        sa = {k: x for k, x in v.items() if k != "cap"}
        arms["S"] = arm_rec(sa, evals(f"{cell}-{v['policy']}", v["cap"], letter, OFF), rets(f"{cell}-{v['policy']}", v["cap"], letter, OFF))
        if v["src"] in ("leg line", "walker"):
            assert arms["S"]["test_falls"] == arms["REF"]["test_falls"] and arms["S"]["ident_falls"] == arms["REF"]["ident_falls"], cell
        res["cells"][cell] = dict(true=true, kp=kp, arms=arms, fixed=c["fixed"])
    Path("s.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"CHECK ok: {nexp} R logs in {SDIR} (registered set, finished, truth, re-stand, no PhysX error, scored); S blocks = leg-line blocks;"
          f" S cap reads reproduce the frozen reads; reference {REF}")
    print(f"s.json: {name}, arms REF ({REF}), S")


LAB = {"REF": None, "S": "S (단일 순차 검정)"}


def fam(cell):
    return next(k for k, _ in FAMS if cell.startswith(k))


def Ssum(rs, a, k):
    return sum(r["arms"][a][k] for r in rs)


def pooled(root, default):
    conds = os.environ.get("D152_CONDS", default).split()
    rows, refs = [], set()
    for c in conds:
        d = json.loads((Path(root) / f"c_{c}" / "s.json").read_text(encoding="utf-8"))
        refs.add(d["ref"])
        rows += [dict(cond=c, cell=k, **v) for k, v in d["cells"].items()]
    assert len(refs) == 1, refs
    return conds, rows, refs.pop()


def verdict(rows, refname, tag):
    tR, tS = Ssum(rows, "REF", "total"), Ssum(rows, "S", "total")
    lim = tR + max(2, math.ceil(0.10 * tR))
    worse = [f"{r['cell']} · {r['cond']} ({r['arms']['REF']['outcome']} -> {r['arms']['S']['outcome']})" for r in rows
             if RANK[r["arms"]["S"]["outcome"]] < RANK[r["arms"]["REF"]["outcome"]]]
    capw = [f"{r['cell']} · {r['cond']}" for r in rows if fam(r["cell"]) in ("none", "pcap") and r["arms"]["S"]["src"] == "walker"]
    c1, c2, c3 = not worse, tS <= lim, not capw
    print(f"\n{tag}1 {'met' if c1 else 'not met'}: 결과 순위가 {refname}보다 낮아진 세션 {len(worse)}개" + (f" ({', '.join(worse)})" if worse else ""))
    print(f"{tag}2 {'met' if c2 else 'not met'}: 총 낙상 (식별 걷기 + 시험 24회, 세션 합) S {tS} 대 {refname} {tR} (허용 {lim})")
    print(f"{tag}3 {'met' if c3 else 'not met'}: W로 넘어간 고장 없음 · 상한 세션 {len(capw)}개" + (f" ({', '.join(capw)})" if capw else ""))
    print(f"\nVERDICT {tag}1 {'met' if c1 else 'not met'} · {tag}2 {'met' if c2 else 'not met'} · {tag}3 {'met' if c3 else 'not met'}"
          f" -> {'PASS' if c1 and c2 and c3 else 'FAIL'}")


def report(root, default, tag, title):
    conds, rows, ref = pooled(root, default)
    refname = {"G": "v3", "FS": "v4"}[ref]
    lab = {"REF": f"{refname} (기준)", "S": "S (단일 순차 검정)"}
    print(title + "\n")
    print(f"조건 {' '.join(conds)}, 세션 {len(rows)}. 기준 = 방법 {refname} ({'얼린 + E′ + G' if ref == 'G' else '얼린 + E′ + G + 낙상 전환 FS'}).")
    print(f"규칙 · 설정 수: {refname} {'14 / 20' if ref == 'G' else '15 / 21'}, S {'11 / 17' if ref == 'G' else '12 / 18'}\n")
    arms = ("REF", "S")
    print("## 고장 무리별 식별 걷기 낙상 (세션 합)")
    print("|무리|세션|" + "|".join(lab[a] for a in arms) + "|")
    print("|---|---:|" + "---:|" * len(arms))
    for p, nm in FAMS + (("", "전체"),):
        rs = [r for r in rows if r["cell"].startswith(p)]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(Ssum(rs, a, "ident_falls")) for a in arms) + "|")
    print("\n## 고장 무리별 총 낙상 (식별 걷기 + 시험 24회, 세션 합; 오라클은 시험만)")
    print("|무리|세션|" + "|".join(lab[a] for a in arms) + "|오라클|")
    print("|---|---:|" + "---:|" * (len(arms) + 1))
    for p, nm in FAMS + (("", "전체"),):
        rs = [r for r in rows if r["cell"].startswith(p)]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(Ssum(rs, a, "total")) for a in arms) + f"|{sum(r['fixed']['oracle']['falls'] for r in rs)}|")
    print("\n## 판정 결과 (세션 수: 맞음 / 대체 G / 놓침 / 틀림)")
    print("|팔|" + "|".join(nm for _, nm in FAMS) + "|전체|")
    print("|---|" + "---|" * (len(FAMS) + 1))
    for a in arms:
        cnt = lambda rs: "/".join(str(sum(r["arms"][a]["outcome"] == o for r in rs)) for o in ("right", "fallback", "missed", "wrong"))  # noqa: E731
        print(f"|{lab[a]}|" + "|".join(cnt([r for r in rows if fam(r["cell"]) == p]) for p, _ in FAMS) + f"|{cnt(rows)}|")
    print("\n## 식별 걷기 시간 (초, 세션 합)")
    print("|팔|" + "|".join(nm for _, nm in FAMS) + "|전체|")
    print("|---|" + "---:|" * (len(FAMS) + 1))
    for a in arms:
        print(f"|{lab[a]}|" + "|".join(f"{Ssum([r for r in rows if fam(r['cell']) == p], a, 'decision_s'):.0f}" for p, _ in FAMS) + f"|{Ssum(rows, a, 'decision_s'):.0f}|")
    print("\n## S의 경로 (세션 수)")
    src = {}
    for r in rows:
        src[r["arms"]["S"]["src"]] = src.get(r["arms"]["S"]["src"], 0) + 1
    print(", ".join(f"{k} {v}" for k, v in sorted(src.items())))
    print(f"\n## S가 {refname}와 다른 세션")
    print(f"|교란 · 칸|S 경로|결정 시점 (초)|c|{refname} 경로 · 결과 · 식별 · 시험|S 경로 · 결과 · 식별 · 시험|")
    print("|---|---|---:|---:|---|---|")
    fa = lambda x: f"{x['route']} · {x['outcome']} · {x['ident_falls']} · {x['test_falls']}"  # noqa: E731
    for r in rows:
        s, g = r["arms"]["S"], r["arms"]["REF"]
        if (s["route"], s["ident_falls"], s["test_falls"], s["outcome"]) != (g["route"], g["ident_falls"], g["test_falls"], g["outcome"]):
            print(f"|{r['cond']} · {r['cell']}|{s['src']} {s.get('fam', '') or ''}|{s.get('t') if s.get('t') is not None else '–'}|"
                  f"{s['c'] if s['c'] is not None else '–'}|{fa(g)}|{fa(s)}|")
    verdict(rows, refname, tag)


def repro(name, log):
    """The condition's scoring reproduces scores.npz on one first-set log (scored again into scores_s_repro.npz)."""
    with np.load("scores.npz") as a, np.load("scores_s_repro.npz") as b:
        ka = sorted(k for k in a.files if k.startswith(log + "/"))
        kb = sorted(k for k in b.files if k.startswith(log + "/"))
        assert ka and ka == kb, (len(ka), len(kb))
        same = lambda x, y: np.array_equal(x, y) if x.dtype.kind in "iubUS" else np.allclose(x, y, rtol=1e-6, atol=1e-9)  # noqa: E731
        diff = [k for k in ka + ["fine_caps", "coarse_names"] if a[k].shape != b[k].shape or not same(a[k], b[k])]
        assert not diff, diff[:3]
        mx = max(float(np.abs(a[k].astype(float) - b[k].astype(float)).max()) if a[k].size else 0.0 for k in ka)
    print(f"REPRO ok: {log} scored again equals scores.npz ({len(ka)} arrays; integers equal, floats within rtol 1e-6, max abs diff {mx:.3g})")


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    if mode == "repro":
        repro(arg, sys.argv[3])
    elif mode == "stagea":
        report(arg, "0 n h1 h2 d1 d2", "A", "# 설계 152 단계 A · 단일 순차 검정 S, 설계 140 개발 세션")
    elif mode == "stageb":
        report(arg, "t1 t2 t3 t4 h3", "B", "# 설계 152 단계 B · 단일 순차 검정 S, 시험 교란 새 시드")
    else:
        assert d90_lib.VOTE == 3, "D132_VOTE=3 needed"
        {"need": need, "los": los, "plan": plan, "guards": guards, "cells": cells}[mode](arg)
