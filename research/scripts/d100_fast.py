"""Design 100 (reported only): falls and cap reach of the fast-command probe logs fast/fcap{CC}_{cond}_*, slot s03 = 0.9 m/s and
slot s06 = 1.2 m/s, beside the design-99 student logs at 0.3/0.6 m/s (same caps). Host python3 (no numpy). Run from the design root."""
import glob
import json

TD = "/mnt/newssd/cjkim/td"


def stats(pattern):
    S = [json.load(open(x)) for x in glob.glob(pattern)]
    if not S:
        return None
    return (len(S), sum(s["active_falls"] for s in S), sum(s["falls"] - s["active_falls"] for s in S),
            100 * sum(s["cap_active_joint_fraction"] for s in S) / len(S))


print("|상한 · 조건|속도 (m/s)|걷기 수|걷기 낙상|정지 구간 낙상|상한 도달 비율|")
print("|---|---|---:|---:|---:|---:|")
for cap in ("43", "48"):
    for c in "n0":
        rows = [("0.3", TD + "/d99/run/logs/pcap%s_%s_20???/s03/summary.json" % (cap, c)),
                ("0.6", TD + "/d99/run/logs/pcap%s_%s_20???/s06/summary.json" % (cap, c)),
                ("0.9", "fast/fcap%s_%s_*/s03/summary.json" % (cap, c)),
                ("1.2", "fast/fcap%s_%s_*/s06/summary.json" % (cap, c))]
        for sp, pat in rows:
            r = stats(pat)
            if r:
                print("|0.%s · %s|%s|%d|%d|%d|%.1f%%|" % (cap, c, sp, r[0], r[1], r[2], r[3]))
