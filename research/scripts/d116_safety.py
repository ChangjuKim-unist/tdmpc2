"""Design 116 criterion S: d108_safety.py with the confirmation walk counted (falls_confirm, only when the session walked it).
Design 108 criterion S (replication of designs 102 and 103): per cap, mean walking falls per nuisance session in the identification +
offset logs <= 1/4 of the planner reference (design 97 for 0.33, 0.36, 0.43; design 98 for 0.30). Same numbers as d100_safety.py and
d103_safety.py. Settling falls (zero action) and falls per speed slot reported. Host python3, run from the design root.
Design 130: with D130_DROP06 (file of log names, as d90_lib.py) the s06 slot of those logs is left out of the per-slot line too
(the session falls come from identification_*.json, which already leave it out).
Design 134: D116_CAPS (default all four) = the caps of the run."""
import json
import os

_D = os.environ.get("D130_DROP06", "")
DROP06 = set(l.strip() for l in open(_D) if l.strip()) if _D else set()

REF = {"0.30": 28.5, "0.33": 29.2, "0.36": 31.8, "0.43": 25.0}  # design 98 (0.30), design 97 (others)
ok = True
CAPS = os.environ.get("D116_CAPS", "").split() or sorted(REF)  # design 134: the caps of the run
for cap, ref in sorted((c, REF[c]) for c in CAPS):
    S = [s for s in json.load(open("identification_%s.json" % cap)).values() if s["cond"] == "n"]
    f = sum(s["falls_ident"] + s["falls_offset"] + s["falls_confirm"] for s in S) / float(len(S))
    st = sum(s["settling"] + s["settling_confirm"] for s in S) / float(len(S))
    ok = ok and f <= 0.25 * ref
    per = sorted(s["falls_ident"] + s["falls_offset"] + s["falls_confirm"] for s in S)
    print("%s n: walking falls per session %.1f (reference %.1f, limit %.3f), sessions %s, settling falls %.1f" % (cap, f, ref, 0.25 * ref, per, st))
    slots = {}
    for s in S:
        for n in s.get("ident_logs", []) + s.get("offset_logs", []) + (s.get("confirm_logs", []) if s["A"]["confirm"] is not None else []):
            for sp in ("s03", "s06"):
                if sp == "s06" and n in DROP06:
                    continue
                p = os.path.join("logs", n, sp, "summary.json")
                if os.path.isfile(p):
                    slots[sp] = slots.get(sp, 0) + int(json.load(open(p))["active_falls"])
    print("   walking falls by speed slot (all nuisance sessions, recorded only): %s" % slots)
print("S %s" % ("met" if ok else "not met"))
