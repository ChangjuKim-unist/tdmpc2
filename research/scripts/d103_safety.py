"""Design 103 criterion S at cap 0.30 (as designs 99-102): mean walking falls per nuisance session in the identification + offset
logs <= 1/4 of design 98 (the same method as design 97, run at cap 0.30). Settling falls (zero action) reported. Host python3, run
from the design root."""
import json

D98 = {"0.30": 28.5}  # design-98 walking falls per nuisance session (identification + offset logs, planner, 180 s)
ok = True
for cap, ref in sorted(D98.items()):
    S = [s for s in json.load(open("identification_%s.json" % cap)).values() if s["cond"] == "n"]
    f = sum(s["falls_ident"] + s["falls_offset"] for s in S) / float(len(S))
    st = sum(s["settling"] for s in S) / float(len(S))
    ok = ok and f <= 0.25 * ref
    print("%s n: walking falls per session %.1f (design 98 %.1f, limit %.2f), settling falls %.1f" % (cap, f, ref, 0.25 * ref, st))
print("S %s" % ("met" if ok else "not met"))
