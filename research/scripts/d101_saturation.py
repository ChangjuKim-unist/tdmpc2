"""Design 101 (reported only): per cap and condition, walking falls, settling falls, cap reach and first-episode forward progress (0 when the first episode ends in a settling fall) of the development
logs (slot s03 = 0.9 m/s, s06 = 1.2 m/s) beside the design-99 student logs (0.3/0.6 m/s) and the design-97 planner logs. Host python3,
run from the design root."""
import glob
import json
import re

TD = "/mnt/newssd/cjkim/td"


def stats(pattern):
    S = [json.load(open(x)) for x in glob.glob(pattern)]
    fw = []
    for x in glob.glob(pattern):
        m = re.findall(r"forward_progress': ([0-9.eE+-]+)", open(x.replace("summary.json", "run.log")).read())
        if m:
            fw.append(float(m[-1]))
    if not S:
        return None
    return (len(S), sum(s["active_falls"] for s in S), sum(s["falls"] - s["active_falls"] for s in S),
            100 * sum(s["cap_active_joint_fraction"] for s in S) / len(S), sum(fw) / len(fw) if fw else float("nan"))


print("|상한 · 조건|걷는 주체 · 속도 (m/s)|걷기 수|걷기 낙상|정지 구간 낙상|상한 도달 비율|첫 에피소드 전진 (m, 평균)|")
print("|---|---|---:|---:|---:|---:|---:|")
for cap in ("33", "36", "43", "48"):
    for c in "n0":
        rows = [("policy 0.9", "logs/pcap%s_%s_23???/s03/summary.json" % (cap, c)),
                ("policy 1.2", "logs/pcap%s_%s_23???/s06/summary.json" % (cap, c)),
                ("policy 0.3", TD + "/d99/run/logs/pcap%s_%s_20???/s03/summary.json" % (cap, c)),
                ("policy 0.6", TD + "/d99/run/logs/pcap%s_%s_20???/s06/summary.json" % (cap, c)),
                ("planner 0.3", TD + "/d97/run/logs/cap%s_%s_*/s03/summary.json" % (cap, c)),
                ("planner 0.6", TD + "/d97/run/logs/cap%s_%s_*/s06/summary.json" % (cap, c))]
        for who, pat in rows:
            r = stats(pat)
            if r:
                print("|0.%s · %s|%s|%d|%d|%d|%.1f%%|%.1f|" % (cap, c, who, r[0], r[1], r[2], r[3], r[4]))
