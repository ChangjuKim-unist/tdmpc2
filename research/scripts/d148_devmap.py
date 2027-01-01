"""Design 148 (registered): v2 development failure map on the design-140 dev sessions (gpu1; simdist image, run in a condition root
td/d148/c_NAME built and run like design 147: d147_setup.sh / d147_run.sh with D147_DIR=td/d148; D132_VOTE=3, D130_DROP06=/run/drop06.txt,
D136_ALL_ENS=1; seed base and evaluation offset of design 140).
Modes:
  allline NAME  the in-log ALL line on R's first-set logs (the rule-D form of the leg line over the ALL hypotheses: d112_trigger.Series with
                the ALL hypotheses, model L, replicate L, blocks of 25 scored rows, T 50 / a 0.85 / m 1.02, no new number): per session
                whether and where it fires (log, slot, tick), R's walking falls / stand-interval falls / walking seconds before it
                (d140_cell.leg_position), the leg line's block, whether it fires first (before the leg line) and within logs 1..3, TW's
                switch log k (tw.json) and R's walking falls in logs 1..k. Writes allline.json.
  report ROOT   pools ROOT/c_NAME for NAME in D148_CONDS (default 0 n h1 h2 d1 d2): sb.json (d147_sb.py cells: arms F, E, ET; fixed arms)
                and allline.json. For the arms E (d140 + rule E') and ET (E + TW): per family falls, the failure map per fault (pooled over
                the dev nuisances) and per nuisance as design 140 (excess = total - oracle; ranking by summed excess, then mean return gap;
                target candidate only with excess > 0 in >= 2 nuisances), the cell grid, decision outcomes, the ALL-line log. No criteria."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402

LEGSET, KMAX = (50, 0.85, 1.02), 3
FAMS = (("none", "고장 없음"), ("pcap", "상한"), ("leg", "다리 K_p 0"), ("pall", "ALL K_p"))


def allline(name):
    from d110_handover import merged
    from d112_trigger import Series, first as first_block
    from d140_cell import leg_position
    from d90_lib import Scores

    class SeriesAll(Series):  # the leg line's run() over the ALL hypotheses
        def __init__(self, Z, rep):
            super().__init__(Z, rep)
            self.legidx = np.nonzero(self.fam == "ALL")[0]
            assert len(self.legidx) > 0

    i, (cname, nui, letter, cset, cal) = L.cond(name)
    Zl = merged("L.npz")
    SL, SA, F = Series(Zl, "L"), SeriesAll(Zl, "L"), Scores("scores.npz")
    tw = json.loads(Path("tw.json").read_text())["rows"]
    out = {}
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        first, second, offs = L.names(i, letter, f)
        stl, sta = SL.run(first), SA.run(first)
        kl, ka = first_block(stl, *LEGSET), first_block(sta, *LEGSET)
        k = tw[cell]["k"]
        rk = [int(x) for x in F.falls(first[:k], L.TI)[:2]] if k else None
        r = dict(fires=ka is not None, block=ka, leg_block=kl, tw_k=k, tw_wcls=tw[cell]["wcls"], r_falls_logs_1_to_k=rk)
        if ka is not None:
            li, sp, t = sta[4][ka]
            fb = leg_position(Zl, sta, first, ka)
            r.update(log=int(li) + 1, slot=str(sp), tick=int(t), falls_before=int(fb[0]), settling_before=int(fb[1]), walk_s_before=float(fb[2]),
                     first=kl is None or ka < kl, within_kmax=int(li) < KMAX)
        out[cell] = r
    Path("allline.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"ALL line {name}: fires in {sum(v['fires'] for v in out.values())} of 12 sessions, first and within logs 1-{KMAX} in "
          f"{sum(bool(v.get('first')) and bool(v.get('within_kmax')) for v in out.values())}")


def report(root):
    conds = os.environ.get("D148_CONDS", "0 n h1 h2 d1 d2").split()
    rows, al = [], {}
    for c in conds:
        d = json.loads((Path(root) / f"c_{c}" / "sb.json").read_text())
        al[c] = json.loads((Path(root) / f"c_{c}" / "allline.json").read_text())
        rows += [dict(cond=c, cell=k, **v) for k, v in d["cells"].items()]
    fam = lambda cell: next(k for k, _ in FAMS if cell.startswith(k))  # noqa: E731
    lab = {"F": "얼린 방법 (설계 140)", "E": "+ 규칙 E′", "ET": "+ 규칙 E′ + TW"}
    arms = [a for a in ("F", "E", "ET") if all(a in r["arms"] for r in rows)]
    print(os.environ.get("D148_TITLE", "# 설계 148 · v2 개발 실패 지도 (설계 140 개발 세션, 개발 교란 " + " · ".join(conds) + ")") + "\n")
    print("## 고장 무리별 낙상 (칸 합; 총 = 식별 걷기 + 시험 24회)")
    print("|무리|칸|" + "|".join(f"{lab[a]} 총 (식별 · 시험)" for a in arms) + "|오라클|")
    print("|---|---:|" + "---:|" * (len(arms) + 1))
    for p, nm in FAMS + (("", "전체"),):
        rs = [r for r in rows if fam(r["cell"]) == p] if p else rows
        cell = lambda a: f"{sum(r['arms'][a]['total'] for r in rs)} ({sum(r['arms'][a]['ident_falls'] for r in rs)} · {sum(r['arms'][a]['test_falls'] for r in rs)})"  # noqa: E731
        print(f"|{nm}|{len(rs)}|" + "|".join(cell(a) for a in arms) + f"|{sum(r['fixed']['oracle']['falls'] for r in rs)}|")
    print("\n## 판정 정확도 (세션 수: 맞음 / 대체 G / 놓침 / 틀림)")
    print("|팔|" + "|".join(nm for _, nm in FAMS) + "|전체|")
    print("|---|" + "---|" * (len(FAMS) + 1))
    for a in arms:
        cnt = lambda rs: "/".join(str(sum(r["arms"][a]["outcome"] == o for r in rs)) for o in ("right", "fallback", "missed", "wrong"))  # noqa: E731
        print(f"|{lab[a]}|" + "|".join(cnt([r for r in rows if fam(r["cell"]) == p]) for p, _ in FAMS) + f"|{cnt(rows)}|")
    for a in [x for x in arms if x != "F"]:
        for r in rows:
            r["ex"] = r["arms"][a]["total"] - r["fixed"]["oracle"]["falls"]
            r["rg"] = r["fixed"]["oracle"]["ret"] - r["arms"][a]["ret"]
        for key, name in (("cell", "고장별 (개발 교란을 모음)"), ("cond", "교란별 (고장을 모음)")):
            agg = {}
            for r in rows:
                g = agg.setdefault(r[key], dict(ex=0, rg=[], pos=0, n=0, ident=0, test=0))
                g["ex"] += r["ex"]; g["rg"].append(r["rg"]); g["pos"] += r["ex"] > 0; g["n"] += 1  # noqa: E702
                g["ident"] += r["arms"][a]["ident_falls"]; g["test"] += r["arms"][a]["test_falls"]  # noqa: E702
            rk = sorted(agg.items(), key=lambda kv: (-kv[1]["ex"], -np.mean(kv[1]["rg"])))
            print(f"\n## 실패 지도 · {lab[a]} · {name} (초과 낙상 = 총 낙상 − 오라클 시험 낙상)")
            print("|순위|" + ("고장" if key == "cell" else "교란") + "|칸 n|초과 낙상 합|초과 > 0인 " + ("교란" if key == "cell" else "칸")
                  + "|식별 걷기 낙상|시험 낙상|return 차이 평균 (오라클 − 팔)|목표 후보 (2+)|")
            print("|---:|---|---:|---:|---:|---:|---:|---:|---|")
            for j, (k, g) in enumerate(rk, 1):
                cand = ("예" if g["pos"] >= 2 and g["ex"] > 0 else "아니오") if key == "cell" else "–"
                print(f"|{j}|{k}|{g['n']}|{g['ex']:+d}|{g['pos']}|{g['ident']}|{g['test']}|{np.mean(g['rg']):+.2f}|{cand}|")
            if key == "cell":
                tg = [k for k, g in rk if g["pos"] >= 2 and g["ex"] > 0]
                print(f"\nTARGET {a}: {tg[0] if tg else 'none'}" + (f" (다음: {', '.join(tg[1:3])})" if len(tg) > 1 else ""))
        print(f"\n## 칸 표 · {lab[a]} (초과 낙상; 칸마다 세션 1, 시험 24회)")
        print("|고장|" + "|".join(conds) + "|")
        print("|---|" + "---:|" * len(conds))
        for f, (cell, *_r) in enumerate(L.FAULTS):
            print(f"|{cell}|" + "|".join(str(next(r["ex"] for r in rows if r["cond"] == c and r["cell"] == cell)) for c in conds) + "|")
    print("\n## 로그 안 ALL 선 (R 첫 세트; 다리 선의 규칙 D 형태와 설정을 ALL 가설에)")
    print("|교란 · 칸|켜짐 (로그 · 슬롯 · 틱)|그 전 R 걷기 낙상|그 전 정지 구간 낙상|다리 선보다 먼저|로그 1–3 안|TW 전환 k · W 종류|R 로그 1–k 걷기 낙상|")
    print("|---|---|---:|---:|---|---|---|---:|")
    nf = 0
    for c in conds:
        for cell, v in al[c].items():
            if not v["fires"] and not v["tw_k"]:
                continue
            nf += v["fires"]
            pos = f"{v['log']} · {v['slot']} · {v['tick']}" if v["fires"] else "안 켜짐"
            print(f"|{c} · {cell}|{pos}|{v.get('falls_before', '–')}|{v.get('settling_before', '–')}|{v.get('first', '–')}|{v.get('within_kmax', '–')}|"
                  f"{v['tw_k'] or '–'} · {v['tw_wcls'] or '–'}|{v['r_falls_logs_1_to_k'][0] if v['r_falls_logs_1_to_k'] else '–'}|")
    print(f"\nALL line fires in {nf} of {12 * len(conds)} dev sessions (the table lists every session where it fires or TW switches)")


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    {"allline": allline, "report": report}[mode](arg)
