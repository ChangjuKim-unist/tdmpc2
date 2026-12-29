"""Design 141 (registered): per-condition comparison of rule E against the frozen method on the same sessions and evaluation seeds
(simdist image, run in a condition root after d141_early.py and its evaluations). Frozen arm = cells.json (d140_cell.py: identification
falls of the logs the frozen method walks + the routed policy's walking falls in 24 tests). Rule-E arm = the same where rule E does not
apply; else the identification falls of the logs rule E walks (early.json) + the walking falls of rule E's routed policy (d135_all
ensemble, or G composed by d127_guard) on the same 24 tests. Per arm: total falls, first return per test (12 rows x units 0 and 1),
quality (action change, torque, roll-pitch rate, speed tracking). Writes cells_e.json and prints one table. Usage: d141_cell.py NAME OFF"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402
from d140_cell import evals  # noqa: E402


def rets(name, cap, letter, off):
    r = []
    for u in L.UNITS:
        d = json.loads((Path("eval") / cap / str(u) / f"{name}_{letter}_s{off}" / "planner_eval.json").read_text())
        assert len(d["rows"]) == 12
        r += [float(x["first_controlled_return"]) for x in d["rows"]]
    return r


def main():
    name, off = sys.argv[1], sys.argv[2]
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    cells = json.loads(Path("cells.json").read_text(encoding="utf-8"))["cells"]
    early = json.loads(Path("early.json").read_text())
    res = dict(cond=name, set=cset, nuisance=nui or "none", letter=letter, cells={})
    print(f"## 조건 {name} ({cset}, {nui or '교란 없음'}) · 규칙 E 대 얼린 방법")
    print("|칸|규칙 E|얼린 경로|규칙 E 경로|얼린 식별 낙상|규칙 E 식별 낙상|얼린 시험 낙상|규칙 E 시험 낙상|얼린 합|규칙 E 합|오라클 시험 낙상|얼린 return|규칙 E return|")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        cap = "%.2f" % L.cap_of(true, kp)
        v, e = cells[cell], early[cell]
        mf = v["arms"]["method"]
        fz = dict(route=v["route"], policy=v["policy"], ident_falls=v["ident_falls"], test_falls=mf["falls"], total=v["ident_falls"] + mf["falls"],
                  ret=mf["ret"], rets=rets(f"{cell}-{v['policy']}", cap, letter, off),
                  quality={k: mf[k] for k in ("action_change", "torque", "sway", "track")}, settling=v["ident_settling"], decision_s=v["decision_s"])
        assert fz["total"] == v["total_method"], cell
        if e["applies"]:
            m = evals(f"{cell}-{e['policy']}", cap, letter, off)
            ea = dict(route=e["route"], policy=e["policy"], ident_falls=e["ident_falls"], test_falls=m["falls"], total=e["ident_falls"] + m["falls"],
                      ret=m["ret"], rets=rets(f"{cell}-{e['policy']}", cap, letter, off),
                      quality={k: m[k] for k in ("action_change", "torque", "sway", "track")}, settling=e["ident_settling"], decision_s=e["decision_s"])
        else:
            ea = dict(fz)
        orc = v["arms"].get("oracle", {}).get("falls")
        res["cells"][cell] = dict(applies=e["applies"], k=e.get("k"), c_e=e.get("c"), c_frozen=v["c"], frozen=fz, early=ea, oracle_falls=orc,
                                  oracle_ret=v["arms"].get("oracle", {}).get("ret"))
        print(f"|{cell}|{'예 (k ' + str(e['k']) + ')' if e['applies'] else '아님'}|{fz['route']}|{ea['route']}|{fz['ident_falls']}|{ea['ident_falls']}|"
              f"{fz['test_falls']}|{ea['test_falls']}|{fz['total']}|{ea['total']}|{orc if orc is not None else '–'}|{fz['ret']:.2f}|{ea['ret']:.2f}|")
    Path("cells_e.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
