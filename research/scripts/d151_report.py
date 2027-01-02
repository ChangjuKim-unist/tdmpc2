"""Design 151 (registered): report of the fall-triggered switch FS (= G + the fall trigger m = 6, d149_gs.py with D149_FALLS=6,
files fs_*) against G (design 149, v3) on condition roots that hold both gs.json (arms E, ET, G) and fs.json (its arm "G" is FS).
Modes (ROOT/c_X for X in D151_CONDS):
  stagea ROOT  dev (default conditions 0 n h1 h2 d1 d2):
     A1: no session outside the ALL family is switched by FS;
     A2 (target): ALL K_p 0.50 identification walking falls, FS <= 0.5 x G (G > 0);
     A3: in no cell is FS's outcome rank below G's (right 2 > fallback 1 > missed = wrong 0).
  stageb ROOT  test nuisances, fresh seeds (default conditions t1 t2 t3 t4 h3):
     B1 (target): over the sessions FS switches and G does not, FS identification walking falls <= 0.5 x G's, with at least 2 such
         sessions (fewer: not met, the effect is not shown);
     B2: in no session is FS's outcome rank below G's;
     B3: total falls (identification + test) of the sessions outside the ALL family, FS <= G + max(2, ceil(0.25 G));
     B4: total falls of all sessions, FS <= G.
Tables: family falls (E, G, FS, oracle), outcomes, sessions FS switches (trigger, log, W class, c, route, falls), and a VERDICT line."""
import json
import math
import os
import sys
from pathlib import Path

FAMS = (("none", "고장 없음"), ("pcap", "상한"), ("leg", "다리 K_p 0"), ("pall", "ALL K_p"))
RANK = {"right": 2, "fallback": 1, "missed": 0, "wrong": 0}
ARMS = ("E", "G", "FS")
LAB = {"E": "E (얼린 + 규칙 E′)", "G": "G (v3)", "FS": "FS (G + 낙상 전환)"}


def fam(cell):
    return next(k for k, _ in FAMS if cell.startswith(k))


def rows_of(root, conds):
    rows = []
    for c in conds:
        gs = json.loads((Path(root) / f"c_{c}" / "gs.json").read_text(encoding="utf-8"))
        fs = json.loads((Path(root) / f"c_{c}" / "fs.json").read_text(encoding="utf-8"))
        tr = json.loads((Path(root) / f"c_{c}" / "fs_trig.json").read_text(encoding="utf-8"))
        for k, v in gs["cells"].items():
            e = v["arms"]["E"]
            assert all(fs["cells"][k]["arms"]["E"][x] == e[x] for x in ("route", "outcome", "ident_falls", "test_falls")), (c, k)
            rows.append(dict(cond=c, cell=k, trig=tr[k], arms={"E": e, "G": v["arms"]["G"], "FS": fs["cells"][k]["arms"]["G"]},
                             oracle=v["fixed"]["oracle"]["falls"] if "oracle" in v["fixed"] else 0))
    return rows


def S(rs, a, k):
    return sum(r["arms"][a][k] for r in rs)


def worse(rows):
    return [f"{r['cond']} · {r['cell']} ({r['arms']['G']['outcome']} -> {r['arms']['FS']['outcome']})" for r in rows
            if RANK[r["arms"]["FS"]["outcome"]] < RANK[r["arms"]["G"]["outcome"]]]


def tables(rows, title):
    print(title + "\n")
    print("## 고장 무리별 식별 걷기 낙상 (칸 합)")
    print("|무리|칸|" + "|".join(LAB[a] for a in ARMS) + "|")
    print("|---|---:|" + "---:|" * len(ARMS))
    for p, nm in FAMS:
        rs = [r for r in rows if fam(r["cell"]) == p]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(S(rs, a, "ident_falls")) for a in ARMS) + "|")
    print(f"|ALL K_p 0.50|{sum(r['cell'] == 'pall50' for r in rows)}|" + "|".join(str(S([r for r in rows if r['cell'] == 'pall50'], a, 'ident_falls')) for a in ARMS) + "|")
    print(f"|전체|{len(rows)}|" + "|".join(str(S(rows, a, "ident_falls")) for a in ARMS) + "|")
    print("\n## 고장 무리별 총 낙상 (식별 걷기 + 시험 24회, 칸 합; 오라클은 시험만)")
    print("|무리|칸|" + "|".join(LAB[a] for a in ARMS) + "|오라클|")
    print("|---|---:|" + "---:|" * (len(ARMS) + 1))
    for p, nm in FAMS:
        rs = [r for r in rows if fam(r["cell"]) == p]
        print(f"|{nm}|{len(rs)}|" + "|".join(str(S(rs, a, "total")) for a in ARMS) + f"|{sum(r['oracle'] for r in rs)}|")
    print(f"|전체|{len(rows)}|" + "|".join(str(S(rows, a, "total")) for a in ARMS) + f"|{sum(r['oracle'] for r in rows)}|")
    print("\n## 판정 정확도 (세션 수: 맞음 / 대체 G / 놓침 / 틀림)")
    print("|팔|" + "|".join(nm for _, nm in FAMS) + "|전체|")
    print("|---|" + "---|" * (len(FAMS) + 1))
    for a in ARMS:
        cnt = lambda rs: "/".join(str(sum(r["arms"][a]["outcome"] == o for r in rs)) for o in ("right", "fallback", "missed", "wrong"))  # noqa: E731
        print(f"|{LAB[a]}|" + "|".join(cnt([r for r in rows if fam(r["cell"]) == p]) for p, _ in FAMS) + f"|{cnt(rows)}|")
    print("\n## 정지 구간 낙상 · 판정까지 걷기 (칸 합)")
    print("|팔|식별 정지 구간 낙상|판정까지 걷기 (초)|")
    print("|---|---:|---:|")
    for a in ARMS:
        print(f"|{LAB[a]}|{S(rows, a, 'ident_settling')}|{S(rows, a, 'decision_s'):.0f}|")
    print("\n## FS가 전환한 세션")
    print("|교란 · 칸|계기|로그 j|W 종류|c|G 경로 · 결과 · 식별 · 시험|FS 경로 · 결과 · 식별 · 시험|")
    print("|---|---|---:|---|---:|---|---|")
    for r in rows:
        f = r["arms"]["FS"]
        if f.get("j"):
            g = r["arms"]["G"]
            print(f"|{r['cond']} · {r['cell']}|{r['trig'].get('by')}|{f['j']}|{f.get('wcls')}|{f['c']}|"
                  f"{g['route']} · {g['outcome']} · {g['ident_falls']} · {g['test_falls']}|{f['route']} · {f['outcome']} · {f['ident_falls']} · {f['test_falls']}|")


def stagea(root):
    rows = rows_of(root, os.environ.get("D151_CONDS", "0 n h1 h2 d1 d2").split())
    tables(rows, "# 설계 151 단계 A · 낙상 전환 FS (개발, 설계 148 세션)")
    sw = [f"{r['cond']} · {r['cell']}" for r in rows if fam(r["cell"]) != "pall" and r["arms"]["FS"].get("j")]
    a50 = [r for r in rows if r["cell"] == "pall50"]
    f50, g50 = S(a50, "FS", "ident_falls"), S(a50, "G", "ident_falls")
    w = worse(rows)
    a1, a2, a3 = not sw, g50 > 0 and f50 <= 0.5 * g50, not w
    print(f"\nA1 {'met' if a1 else 'not met'}: FS가 전환한 ALL 밖 세션 {len(sw)}개" + (f" ({', '.join(sw)})" if sw else ""))
    print(f"A2 {'met' if a2 else 'not met'}: ALL K_p 0.50 식별 걷기 낙상 FS {f50} 대 G {g50} (허용 {0.5 * g50:.1f})")
    print(f"A3 {'met' if a3 else 'not met'}: 결과 순위가 G보다 낮아진 칸 {len(w)}개" + (f" ({', '.join(w)})" if w else ""))
    print(f"\nVERDICT A1 {'met' if a1 else 'not met'} · A2 {'met' if a2 else 'not met'} · A3 {'met' if a3 else 'not met'} -> {'PASS' if a1 and a2 and a3 else 'FAIL'}")


def stageb(root):
    rows = rows_of(root, os.environ.get("D151_CONDS", "t1 t2 t3 t4 h3").split())
    tables(rows, "# 설계 151 단계 B · 낙상 전환 FS (시험 교란, 새 시드)")
    new = [r for r in rows if r["arms"]["FS"].get("j") and not r["arms"]["G"].get("j")]
    fn, gn = S(new, "FS", "ident_falls"), S(new, "G", "ident_falls")
    rest = [r for r in rows if fam(r["cell"]) != "pall"]
    fo, go = S(rest, "FS", "total"), S(rest, "G", "total")
    ft, gt = S(rows, "FS", "total"), S(rows, "G", "total")
    w = worse(rows)
    b1 = len(new) >= 2 and fn <= 0.5 * gn
    b2 = not w
    lim = go + max(2, math.ceil(0.25 * go))
    b3 = fo <= lim
    b4 = ft <= gt
    print(f"\nB1 {'met' if b1 else 'not met'}: FS만 전환한 세션 {len(new)}개, 식별 걷기 낙상 FS {fn} 대 G {gn} (허용 {0.5 * gn:.1f}, 세션 2개 이상)")
    print(f"B2 {'met' if b2 else 'not met'}: 결과 순위가 G보다 낮아진 세션 {len(w)}개" + (f" ({', '.join(w)})" if w else ""))
    print(f"B3 {'met' if b3 else 'not met'}: ALL 밖 세션 총 낙상 FS {fo} 대 G {go} (허용 {lim})")
    print(f"B4 {'met' if b4 else 'not met'}: 전체 총 낙상 FS {ft} 대 G {gt}")
    ok = b1 and b2 and b3 and b4
    print(f"\nVERDICT B1 {'met' if b1 else 'not met'} · B2 {'met' if b2 else 'not met'} · B3 {'met' if b3 else 'not met'} · "
          f"B4 {'met' if b4 else 'not met'} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    {"stagea": stagea, "stageb": stageb}[mode](arg)
