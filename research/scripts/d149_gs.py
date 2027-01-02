"""Design 149 (registered): the gated in-log switch G on a scoreboard condition root (stage A: gpu1 td/d149/a/c_X = hard-link copy of
td/d148/c_X, after d147_run.sh; simdist image, run in the root with D132_VOTE=3, D130_DROP06=/run/drop06.txt, D136_ALL_ENS=1; seed base
and evaluation offset of the run: stage A D140_SEED_BASE unset = 140000, D149_OFF = 140000).
G per session:
  ALL line: the rule-D form of the leg line over the ALL hypotheses (d112_trigger.Series with the ALL hypotheses; model L, replicate L,
  blocks of 25 scored rows over R's first-set logs in order; first block with rows >= 50, J_ALL / J_none < 0.85 and margin >= 1.02 -- the
  leg line's own setting, no new number; the design-148 allline code).
  Switch: the ALL line fires in R's first-set logs 1..3 (KMAX, as TW) before the leg line -> R stops at that block (log j) and W (d143_ka)
  walks first-set logs j..6 (log j again from its start, same name and seed). W class = decide_first over those logs (vote 3, frozen
  setting). ALL -> the six W offset logs (known cap 0.36), c = round(read(W logs) - round(read(W offsets) - 0.36, 2), 2), route allens if
  c > 0.30 else guard (the design-136 ALL rule); not ALL -> E's path plus the W logs' walking falls. No switch -> G = E (rule E' acts only
  in sessions G does not switch). TW's trigger (single-log ALL vote) is not used.
  W logs TW already walked (logs_w: first-set logs k+1..6 of a TW switch, the offsets of a TW W-class-ALL session) are shared; the others
  are walked into logs_w1 and scored with the same W calibration (fcal_w -> scores_w1.npz).
  Identification-walk falls of a switched session (d140 definition): R's walking falls before the switching block (d140_cell.leg_position)
  + the W logs j..6 + the W offsets (W walks the whole log j, so the count is conservative); stand-interval falls and walking seconds apart.
  G's routed policy is evaluated on the same test episodes when it differs from E's (evals_g.txt; G composite by d127_guard).
Modes:
  alltrig NAME  gs_trig.json; prints the W first-set jobs TW did not walk ("logs_w1 1 JOB").
  woffs NAME    after those logs are scored: gs_wclass.json; prints the W offset jobs TW did not walk.
  plan NAME     gs_plan.json (G per cell without test falls) and evals_g.txt (the evaluation lines G needs).
  guards NAME   prints "CELL CAP" for G guard routes whose G composite is not in eval/ yet (d127_guard input).
  cells NAME    checks (logs_w1 registered set, finished, truth, re-stand, PhysX, scored; ALL line = design-148 allline.json when present;
                G = E where G does not switch) and gs.json (arms E, ET from sb.json and G, with test falls).
  stagea ROOT   pools ROOT/c_X for X in D149_CONDS (default "0 n h1 h2 d1 d2"): criteria
     A1: no cap session switched by G;
     A2: ALL-family identification walking falls, G <= ET + max(2, ceil(0.25 ET));
     A3: in no cell is G's outcome rank below E's (right 2 > fallback 1 > missed = wrong 0);
     tables (family falls, outcomes, switched sessions) and a VERDICT line.
  stageb ROOT   stage B (test nuisances, fresh seeds): pools ROOT/c_X for X in D149_CONDS (default "t1 t2 t3 t4 h3"): criteria
     B1 (target): ALL-family identification walking falls, G <= 0.5 x E (E > 0);
     B2: in no session is G's outcome rank below E's;
     B3: non-ALL total falls (identification + test), G <= E + max(2, ceil(0.25 E));
     B4 (only with D149_TW=1, design 146 passed): total falls of all sessions G <= ET and wrong outcomes G <= ET;
     the same tables and a VERDICT line.
Design-151 options (unset = design 149 unchanged): D149_FALLS=m adds the fall trigger (the first block of R's first-set logs 1..KMAX at
whose end R's cumulative walking falls of the session reach m; the switch block is the earlier of it and the ALL line, before the leg
line); D149_PFX (file prefix, default gs: PFX_trig.json, PFX_wclass.json, PFX_plan.json, PFX.json), D149_EVALS (default evals_g.txt),
D149_WDIR / D149_WSC (W log folder and its scores, default logs_w1 / scores_w1.npz), D149_WHAVE (space-separated W log folders whose
finished logs are reused like TW's, e.g. logs_w1 of G; their scores must be in scores_w1.npz)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402
import d90_lib  # noqa: E402
from d144_tw import KMAX, LEGSET, PHYSX, RANK, W, falls3, job, read  # noqa: E402

d90_lib.ACCEPT, d90_lib.MARGIN, d90_lib.MIN_NONE = 0.997, 1.05, 1000000000
OFF = os.environ.get("D149_OFF", "140000")
FALLS = int(os.environ.get("D149_FALLS", "") or 0)  # design 151 (0 = no fall trigger, design 149)
PFX = os.environ.get("D149_PFX", "") or "gs"
EVALS = os.environ.get("D149_EVALS", "") or "evals_g.txt"
WDIR = os.environ.get("D149_WDIR", "") or "logs_w1"
WSC = os.environ.get("D149_WSC", "") or "scores_w1.npz"
WHAVE = os.environ.get("D149_WHAVE", "").split()
FAMS = (("none", "고장 없음"), ("pcap", "상한"), ("leg", "다리 K_p 0"), ("pall", "ALL K_p"))


def series():
    from d110_handover import merged
    from d112_trigger import Series

    class SeriesAll(Series):  # the leg line's run() over the ALL hypotheses (as d148_devmap.py allline)
        def __init__(self, Z, rep):
            super().__init__(Z, rep)
            self.legidx = np.nonzero(self.fam == "ALL")[0]
            assert len(self.legidx) > 0
    Zl = merged("L.npz")
    return Zl, Series(Zl, "L"), SeriesAll(Zl, "L")


def wscores():
    from d110_handover import merged
    paths = [p for p in dict.fromkeys(("scores_w.npz", "scores_w1.npz", WSC)) if Path(p).is_file()]
    return merged(",".join(paths)) if paths else None


def jload(p, default=None):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else default


def cells_of(name):
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        first, second, offs = L.names(i, letter, f)
        yield i, letter, nui, f, cell, true, kp, first, offs


def tw_have(cell, first, offs):
    """W logs TW walked for this session (design 144: logs k+1..6 on a switch, the six offsets when its W class is ALL)."""
    trig, wcls = jload("trigger.json", {}), jload("wclass.json", {})
    k = trig.get(cell, {}).get("k")
    hf, ho = (set(first[k:]) if k else set()), (set(offs) if wcls.get(cell) == "ALL" else set())
    for d in WHAVE:  # design 151: finished W logs of another folder (G's logs_w1) are reused
        hf |= {n for n in first if (Path(d) / n / "finished.txt").is_file()}
        ho |= {n for n in offs if (Path(d) / n / "finished.txt").is_file()}
    return hf, ho


def alltrig(name):
    from d112_trigger import first as first_block
    Zl, SL, SA = series()
    out, jobs = {}, []
    for i, letter, nui, f, cell, true, kp, first, offs in cells_of(name):
        stl, sta = SL.run(first), SA.run(first)
        kl, ka = first_block(stl, *LEGSET), first_block(sta, *LEGSET)
        kt = ka
        if FALLS:  # design 151: fall trigger (cumulative R walking falls >= FALLS at a block end in logs 1..KMAX)
            from d140_cell import leg_position
            kf = next((k for k in range(len(sta[4])) if sta[4][k][0] < KMAX and leg_position(Zl, sta, first, k)[0] >= FALLS), None)
            kt = min([k for k in (ka, kf) if k is not None], default=None)
        j = None
        if kt is not None and (kl is None or kt < kl) and sta[4][kt][0] < KMAX:
            j = int(sta[4][kt][0]) + 1
        if FALLS:
            out[cell] = dict(j=j, block=kt, pos=[int(sta[4][kt][0]), str(sta[4][kt][1]), int(sta[4][kt][2])] if kt is not None else None,
                             leg_block=kl, all_block=ka, fall_block=kf, by=("ALL" if kt == ka else "falls") if j else None)
        else:
            out[cell] = dict(j=j, block=ka, pos=[int(sta[4][ka][0]), str(sta[4][ka][1]), int(sta[4][ka][2])] if ka is not None else None, leg_block=kl)
        if j:
            hf, ho = tw_have(cell, first, offs)
            jobs += [job(WDIR, n, L.cap_of(true, kp), kp, letter) for n in first[j - 1:] if n not in hf]
    Path(f"{PFX}_trig.json").write_text(json.dumps(out, indent=1) + "\n")
    if jobs:
        print("\n".join(jobs))


def woffs(name):
    at = jload(f"{PFX}_trig.json")
    Zw = wscores()
    out, jobs = {}, []
    for i, letter, nui, f, cell, true, kp, first, offs in cells_of(name):
        j = at[cell]["j"]
        if not j:
            continue
        c = Zw.decide_first(first[j - 1:], L.TI, "A")[0]
        out[cell] = c
        hf, ho = tw_have(cell, first, offs)
        if c == "ALL":
            jobs += [job(WDIR, n, L.KNOWN, kp, letter) for n in offs if n not in ho]
    Path(f"{PFX}_wclass.json").write_text(json.dumps(out, indent=1) + "\n")
    if jobs:
        print("\n".join(jobs))


def policy_of(route, e_route, e_policy):
    if route == e_route:
        return e_policy
    return {"allens": "%s_ens" % L.ALLENS[0], "guard": "d128_g_ens"}[route]


def plan(name):
    os.environ.setdefault("D136_ALL_ENS", "1")
    from d140_cell import leg_position, outcome
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    at, wc = jload(f"{PFX}_trig.json"), jload(f"{PFX}_wclass.json", {})
    sb = jload("sb.json")["cells"]
    Zl, SL, SA = series()
    Zw = wscores()
    out, jobs, ndiff = {}, [], 0
    keys = ("route", "policy", "c", "ident_falls", "ident_settling", "decision_s", "outcome")
    for i_, letter_, nui_, f, cell, true, kp, first, offs in cells_of(name):
        e = sb[cell]["arms"]["E"]
        a = at[cell]
        j = a["j"]
        if not j:
            g = dict({k: e[k] for k in keys}, src="E")
        else:
            sta = SA.run(first)
            fr = np.array(leg_position(Zl, sta, first, a["block"]), dtype=float)
            wl = first[j - 1:]
            if wc[cell] == "ALL":
                c = round(read(Zw, wl) - round(read(Zw, offs) - L.KNOWN, 2), 2)
                rt = "allens" if c > 0.30 + 1e-9 else "guard"
                ft = fr + falls3(Zw, wl) + falls3(Zw, offs)
                g = dict(src="G", route=rt, policy=policy_of(rt, e["route"], e["policy"]), c=c,
                         outcome=outcome(cell, true, rt, {"A": {"cls": "ALL", "c": c, "covered": None}}))
            else:
                ft = np.array([e["ident_falls"], e["ident_settling"], e["decision_s"]], dtype=float) + falls3(Zw, wl)
                g = dict({k: e[k] for k in ("route", "policy", "c", "outcome")}, src="E+W")
            g.update(ident_falls=int(ft[0]), ident_settling=int(ft[1]), decision_s=round(float(ft[2]), 2))
        g.update(j=j, wcls=wc.get(cell))
        cap = L.cap_of(true, kp)
        if g["policy"] != e["policy"]:
            ndiff += 1
            if g["route"] == "allens":
                jobs += L.ev("s", f"{cell}-{g['policy']}", L.members(*L.ALLENS), letter, cap, kp, int(OFF))
            else:
                jobs += L.ev("s", f"{cell}-{L.F1[0]}_ens", L.members(*L.F1), letter, cap, kp, int(OFF)) + \
                    L.ev("s", f"{cell}-{L.LL[0]}_ens", L.members(*L.LL), letter, cap, kp, int(OFF))
        g["cap"] = "%.2f" % cap
        out[cell] = g
    Path(f"{PFX}_plan.json").write_text(json.dumps(out, indent=1) + "\n")
    Path(EVALS).write_text("".join(x + "\n" for x in jobs))
    print(f"G {name}: switched {sum(bool(v['j']) for v in out.values())}, W class ALL {sum(v['src'] == 'G' for v in out.values())}, "
          f"E+W {sum(v['src'] == 'E+W' for v in out.values())}, policy differs from E {ndiff}; evaluation lines {len(jobs)}")


def guards(name):
    g = jload(f"{PFX}_plan.json")
    for cell, v in g.items():
        if v["route"] == "guard" and not all((Path("eval") / v["cap"] / str(u) / f"{cell}-d128_g_ens_n_s{OFF}" / "planner_eval.json").is_file()
                                             for u in L.UNITS):
            print(cell, v["cap"])


def checks(name):
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    at, wc = jload(f"{PFX}_trig.json"), jload(f"{PFX}_wclass.json", {})
    Zw = wscores()
    bad, expect = [], {}
    for i_, letter_, nui_, f, cell, true, kp, first, offs in cells_of(name):
        j = at[cell]["j"]
        if not j:
            continue
        hf, ho = tw_have(cell, first, offs)
        for n in first[j - 1:]:
            if n not in hf:
                expect[n] = (L.cap_of(true, kp), L.kp_arg(kp))
        if wc.get(cell) == "ALL":
            for n in offs:
                if n not in ho:
                    expect[n] = (L.KNOWN, L.kp_arg(kp))
        for n in list(first[j - 1:]) + (list(offs) if wc.get(cell) == "ALL" else []):
            if Zw is None or f"{n}/s03/tick" not in Zw.z:
                bad.append(f"W log {n} not scored")
    got = {d.name for d in Path(WDIR).iterdir()} if Path(WDIR).is_dir() else set()
    if got != set(expect):
        bad.append(f"{WDIR} differs from the registered set: extra {sorted(got - set(expect))}, missing {sorted(set(expect) - got)}")
    for n, (cap, kp) in sorted(expect.items()):
        d = Path(WDIR) / n
        if not (d / "finished.txt").is_file():
            bad.append(f"W log {n} not finished")
            continue
        t = (d / "truth.txt").read_text().split()
        if not (abs(float(t[0]) - cap) < 1e-9 and t[1] == kp and t[2] == (nui or "none") and t[3] == n.split("_")[-1] and t[4] == str(L.TI)
                and t[5].startswith(W + "/") and "vary" in t and t[-1] == "restand"):
            bad.append(f"W log truth {n}: {' '.join(t)}")
        for sp in ("s03", "s06"):
            if PHYSX.search((d / sp / "run.log").read_text(errors="replace")):
                bad.append(f"PhysX GPU error in W log {n}/{sp}")
    gt = jload("gs_trig.json") if FALLS else None
    if gt is not None:  # design 151: the ALL line and the leg line must be G's
        for cell, a in at.items():
            if a["all_block"] != gt[cell]["block"] or a["leg_block"] != gt[cell]["leg_block"]:
                bad.append(f"ALL line or leg line of {cell} differs from G (gs_trig.json)")
    al = jload("allline.json") if not FALLS else None
    if al is not None:  # stage A: the ALL line must be the design-148 one
        for cell, a in at.items():
            r = al[cell]
            if (a["block"] is not None) != r["fires"] or a["block"] != r["block"] or a["leg_block"] != r["leg_block"]:
                bad.append(f"ALL line of {cell} differs from design 148 allline.json")
    return bad, len(expect)


def cells(name):
    from d140_cell import evals
    from d141_cell import rets
    from d147_sb import arm_rec
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    bad, nexp = checks(name)
    g = jload(f"{PFX}_plan.json")
    sb = jload("sb.json")
    for cell, v in g.items():
        e = sb["cells"][cell]["arms"]["E"]
        if not v["j"] and any(v[k] != e[k] for k in ("route", "policy", "ident_falls", "outcome")):
            bad.append(f"G differs from E in {cell} without a switch")
    if bad:
        print("CHECK FAIL"); print("\n".join("  " + b for b in bad)); sys.exit(1)
    res = dict(cond=name, set=sb["set"], nuisance=sb["nuisance"], letter=letter, cells={})
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        c = sb["cells"][cell]
        v = g[cell]
        arms = {a: c["arms"][a] for a in ("E", "ET") if a in c["arms"]}
        ga = {k: x for k, x in v.items() if k != "cap"}
        arms["G"] = arm_rec(ga, evals(f"{cell}-{v['policy']}", v["cap"], letter, OFF), rets(f"{cell}-{v['policy']}", v["cap"], letter, OFF))
        res["cells"][cell] = dict(true=true, kp=kp, arms=arms, fixed=c["fixed"])
    Path(f"{PFX}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if FALLS:
        print(f"CHECK ok: {nexp} W logs in {WDIR} (registered set, finished, truth, re-stand, no PhysX error, scored); ALL and leg lines as G;"
              f" fall trigger m = {FALLS}; G = E where there is no switch")
    else:
        print(f"CHECK ok: {nexp} W logs in logs_w1 (registered set, finished, truth, re-stand, no PhysX error, scored); ALL line as design 148"
              f"{'' if jload('allline.json') is not None else ' (no allline.json)'}; G = E where G does not switch")
    print(f"{PFX}.json: {name}, arms {', '.join(arms)}")


ARMS = ("E", "ET", "G")
LAB = {"E": "E (얼린 + 규칙 E′)", "ET": "ET (E + TW)", "G": "G (E + ALL 선 전환)"}


def fam(cell):
    return next(k for k, _ in FAMS if cell.startswith(k))


def S(rs, a, k):
    return sum(r["arms"][a][k] for r in rs)


def pooled(root, default):
    conds = os.environ.get("D149_CONDS", default).split()
    rows = []
    for c in conds:
        d = json.loads((Path(root) / f"c_{c}" / "gs.json").read_text(encoding="utf-8"))
        rows += [dict(cond=c, cell=k, **v) for k, v in d["cells"].items()]
    return conds, rows


def worse_than(rows, ref):
    return [f"{r['cell']} · {r['cond']} ({r['arms'][ref]['outcome']} -> {r['arms']['G']['outcome']})" for r in rows
            if RANK[r["arms"]["G"]["outcome"]] < RANK[r["arms"][ref]["outcome"]]]


def stagea(root):
    conds, rows = pooled(root, "0 n h1 h2 d1 d2")
    allr = [r for r in rows if fam(r["cell"]) == "pall"]
    capsw = [r for r in rows if fam(r["cell"]) == "pcap" and r["arms"]["G"]["j"]]
    gA, tA = S(allr, "G", "ident_falls"), S(allr, "ET", "ident_falls")
    limA = tA + max(2, math.ceil(0.25 * tA))
    worse = worse_than(rows, "E")
    a1, a2, a3 = not capsw, gA <= limA, not worse
    print(os.environ.get("D149_TITLE", "# 설계 149 단계 A · ALL 선으로 거르는 로그 안 전환 (G), 설계 140 개발 세션") + "\n")
    print(f"조건 {' '.join(conds)}, 칸 {len(rows)}. E · ET는 설계 148 출력, G는 이 설계.\n")
    tables(rows)
    print(f"\nA1 {'met' if a1 else 'not met'}: G가 전환한 상한 세션 {len(capsw)}개" + (f" ({', '.join(r['cell'] + ' · ' + r['cond'] for r in capsw)})" if capsw else ""))
    print(f"A2 {'met' if a2 else 'not met'}: ALL 무리 식별 걷기 낙상 G {gA} 대 ET {tA} (한도 {limA}; E {S(allr, 'E', 'ident_falls')})")
    print(f"A3 {'met' if a3 else 'not met'}: 결과 순위가 E보다 낮아진 칸 {len(worse)}개" + (f" ({', '.join(worse)})" if worse else ""))
    print(f"\nVERDICT A1 {'met' if a1 else 'not met'} · A2 {'met' if a2 else 'not met'} · A3 {'met' if a3 else 'not met'}"
          f" -> {'PASS' if a1 and a2 and a3 else 'FAIL'}")


def stageb(root):
    tw = os.environ.get("D149_TW", "") == "1"
    conds, rows = pooled(root, "t1 t2 t3 t4 h3")
    allr = [r for r in rows if fam(r["cell"]) == "pall"]
    rest = [r for r in rows if fam(r["cell"]) != "pall"]
    gA, eA = S(allr, "G", "ident_falls"), S(allr, "E", "ident_falls")
    gO, eO = S(rest, "G", "total"), S(rest, "E", "total")
    limO = eO + max(2, math.ceil(0.25 * eO))
    worse = worse_than(rows, "E")
    b1, b2, b3 = eA > 0 and gA <= 0.5 * eA, not worse, gO <= limO
    capsw = [r for r in rows if fam(r["cell"]) == "pcap" and r["arms"]["G"]["j"]]
    print(os.environ.get("D149_TITLE", "# 설계 149 단계 B · ALL 선으로 거르는 로그 안 전환 (G), 시험 교란 새 시드") + "\n")
    print(f"조건 {' '.join(conds)}, 세션 {len(rows)}. ET를 판정에 씀(B4): {'예 (설계 146 통과)' if tw else '아니오'}\n")
    tables(rows)
    print(f"\n(기준 아님) G가 전환한 상한 세션 {len(capsw)}개" + (f" ({', '.join(r['cell'] + ' · ' + r['cond'] for r in capsw)})" if capsw else ""))
    print(f"\nB1 {'met' if b1 else 'not met'}: ALL 무리 식별 걷기 낙상 G {gA} 대 E {eA} (허용 {0.5 * eA:.1f})")
    print(f"B2 {'met' if b2 else 'not met'}: 결과 순위가 E보다 낮아진 세션 {len(worse)}개" + (f" ({', '.join(worse)})" if worse else ""))
    print(f"B3 {'met' if b3 else 'not met'}: ALL이 아닌 세션 총 낙상 G {gO} 대 E {eO} (허용 {limO})")
    line = f"VERDICT B1 {'met' if b1 else 'not met'} · B2 {'met' if b2 else 'not met'} · B3 {'met' if b3 else 'not met'}"
    ok = b1 and b2 and b3
    if tw:
        gT, tT = S(rows, "G", "total"), S(rows, "ET", "total")
        gW, tW = sum(r["arms"]["G"]["outcome"] == "wrong" for r in rows), sum(r["arms"]["ET"]["outcome"] == "wrong" for r in rows)
        b4 = gT <= tT and gW <= tW
        print(f"B4 {'met' if b4 else 'not met'}: 총 낙상 G {gT} 대 ET {tT}, 틀림 G {gW} 대 ET {tW}")
        line += f" · B4 {'met' if b4 else 'not met'}"
        ok = ok and b4
    print(f"\n{line} -> {'PASS' if ok else 'FAIL'}")


def tables(rows):
    arms, lab = ARMS, LAB
    print("## 고장 무리별 식별 걷기 낙상 (칸 합)")
    print("|무리|칸|" + "|".join(lab[a] for a in arms) + "|")
    print("|---|---:|" + "---:|" * len(arms))
    for p, nm in FAMS + (("", "전체"),):
        rs = [r for r in rows if r["cell"].startswith(p)]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(S(rs, a, "ident_falls")) for a in arms) + "|")
    print("\n## 고장 무리별 총 낙상 (식별 걷기 + 시험 24회, 칸 합; 오라클은 시험만)")
    print("|무리|칸|" + "|".join(lab[a] for a in arms) + "|오라클|")
    print("|---|---:|" + "---:|" * (len(arms) + 1))
    for p, nm in FAMS + (("", "전체"),):
        rs = [r for r in rows if r["cell"].startswith(p)]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(S(rs, a, "total")) for a in arms) + f"|{sum(r['fixed']['oracle']['falls'] for r in rs)}|")
    print("\n## 판정 정확도 (세션 수: 맞음 / 대체 G / 놓침 / 틀림)")
    print("|팔|" + "|".join(nm for _, nm in FAMS) + "|전체|")
    print("|---|" + "---|" * (len(FAMS) + 1))
    for a in arms:
        cnt = lambda rs: "/".join(str(sum(r["arms"][a]["outcome"] == o for r in rs)) for o in ("right", "fallback", "missed", "wrong"))  # noqa: E731
        print(f"|{lab[a]}|" + "|".join(cnt([r for r in rows if fam(r["cell"]) == p]) for p, _ in FAMS) + f"|{cnt(rows)}|")
    print("\n## 정지 구간 낙상 · 판정까지 걷기 (칸 합)")
    print("|팔|식별 정지 구간 낙상|판정까지 걷기 (초)|")
    print("|---|---:|---:|")
    for a in arms:
        print(f"|{lab[a]}|{S(rows, a, 'ident_settling')}|{S(rows, a, 'decision_s'):.0f}|")
    print("\n## G가 전환한 세션")
    print("|교란 · 칸|로그 j|W 종류|c|E 경로 · 결과 · 식별 · 시험|ET 경로 · 결과 · 식별 · 시험|G 경로 · 결과 · 식별 · 시험|")
    print("|---|---:|---|---:|---|---|---|")
    fa = lambda x: f"{x['route']} · {x['outcome']} · {x['ident_falls']} · {x['test_falls']}"  # noqa: E731
    for r in rows:
        g = r["arms"]["G"]
        if g["j"]:
            print(f"|{r['cond']} · {r['cell']}|{g['j']}|{g['wcls']}|{g['c'] if g['c'] is not None else '–'}|{fa(r['arms']['E'])}|{fa(r['arms']['ET'])}|{fa(g)}|")


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    if mode not in ("stagea", "stageb"):
        assert d90_lib.VOTE == 3, "D132_VOTE=3 needed"
    {"alltrig": alltrig, "woffs": woffs, "plan": plan, "guards": guards, "cells": cells, "stagea": stagea, "stageb": stageb}[mode](arg)
