"""Design 116 identification: d102_identify.py (class setting from D102_CLASS), then the confirmation walk (rule C).
Per session the second identification set is IPRE{CC}_{cond}_{b + 50 + 10 k + j}, j = 1..NI (same TI). For each replicate whose
first-set class is "cap", the second set is decided from zero evidence with the same setting (d90_lib globals set by
d102_identify.py); if it is not "cap" the class becomes "none" (key "unconfirmed" true). When replicate A is unconfirmed the
session's range "lo" is removed, so d100_ranges.py, d100_tests.py and d96_report.py treat it as a class failure in K2.
Falls of the second set: "falls_confirm" counts them only when replicate A walked it (first-set class "cap"), as in deployment;
"falls_confirm_all" always. Size and range come from the first set (d100_identify.py unchanged).
Design 140: D140_LAZY=1 (default off) allows a session without its second set when its replicate-A first-set class is not "cap"
(the set is walked only then); replicate B (recorded) then has no confirmation ("confirm_missing").
Arguments as d100_identify.py. Usage (simdist image): D102_CLASS="A M N" d116_identify.py SCORES.npz OUT.json TRUE ... READ"""
import json
import runpy
import sys
from pathlib import Path

here = Path(__file__).parent
runpy.run_path(str(here / "d102_identify.py"), run_name="__main__")
sys.path.insert(0, str(here))
import d90_lib  # noqa: E402

Z = d90_lib.Scores(sys.argv[1])
out, true = Path(sys.argv[2]), float(sys.argv[3])
base = {"n": int(sys.argv[4]), "0": int(sys.argv[5])}
NI, TI, ipre = int(sys.argv[8]), float(sys.argv[9]), sys.argv[13]
print(f"confirmation walk: thresholds ACCEPT {d90_lib.ACCEPT} MARGIN {d90_lib.MARGIN} MIN_NONE {d90_lib.MIN_NONE}")
res = json.loads(out.read_text())
for key, s in res.items():
    cond, k = s["cond"], int(key[1:])
    sec = [f"{ipre}{round(true * 100):02d}_{cond}_{base[cond] + 50 + 10 * k + j}" for j in range(1, NI + 1)]
    have = all(n in Z.logs for n in sec)
    walked = s["A"]["cls"] == "cap"
    if not have:  # design 140
        assert __import__("os").environ.get("D140_LAZY", "") == "1" and not walked and not any(n in Z.logs for n in sec), sec
    s["confirm_logs"] = sec
    for rep in "AB":
        r = s[rep]
        if not have:
            r["confirm_missing"] = True
        r["confirm"] = Z.decide(sec, TI, rep)[0] if r["cls"] == "cap" and have else None
        r["unconfirmed"] = bool(r["cls"] == "cap" and r["confirm"] != "cap")
        if r["unconfirmed"]:
            r["cls"] = "none"
    if s["A"]["unconfirmed"]:
        s.pop("lo", None)
    fc = Z.falls(sec, TI) if have else (0, 0, 0.0)
    s["falls_confirm_all"], s["settling_confirm_all"] = fc[0], fc[1]
    s["falls_confirm"], s["settling_confirm"] = (fc[0], fc[1]) if walked else (0, 0)
    print(f"confirm {true:.2f} {key}: A {s['A']['cls']} (second set {s['A']['confirm']}) | B {s['B']['cls']} (second set {s['B']['confirm']}) | "
          f"second-set falls {fc[0]} settling {fc[1]} walked {walked}")
out.write_text(json.dumps(res, indent=1) + "\n")
