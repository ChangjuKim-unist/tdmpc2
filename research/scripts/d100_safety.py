"""Design 100 criterion S (as design 99): per cap, mean walking falls per nuisance session in the identification + offset logs
<= 1/4 of design 97. Settling falls (zero action) reported. Host python3, run from the design root."""
import json

D97 = {"0.33": 29.2, "0.36": 31.8, "0.43": 25.0}  # design-97 walking falls per nuisance session (identification + offset logs)
ok = True
for cap, ref in sorted(D97.items()):
    S = [s for s in json.load(open("identification_%s.json" % cap)).values() if s["cond"] == "n"]
    f = sum(s["falls_ident"] + s["falls_offset"] for s in S) / float(len(S))
    st = sum(s["settling"] for s in S) / float(len(S))
    ok = ok and f <= 0.25 * ref
    print("%s n: walking falls per session %.1f (design 97 %.1f, limit %.2f), settling falls %.1f" % (cap, f, ref, 0.25 * ref, st))
print("S %s" % ("met" if ok else "not met"))
