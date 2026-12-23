"""Design 118: preservation criterion P and the recorded motion-quality measures.
Mode "reset": teacher logs OLD/t{LEG}0_{c}_{seed} (design-107 teacher) and NEW/... (continued teacher, same names and seeds) walked
from a normal reset (d107_tlog_job.sh). Per leg and condition: logs, mean walking falls per log [max] and zero-fall share old -> new,
then the quality measures over all walking rows per arm, then "P 만족|불만족" (new mean <= old mean + 0.25 in each of the 8 cells).
Mode "switch": switch logs SWLOGS/sw_{NAME} of SWITCH.txt (NAME LEG SW03 SW06, d112_trigger.py test). Rows from the switch on (as
d112_switch_report.py: s03 rows >= SW03 when SW03 >= 0, s06 rows >= max(SW06, 0)); quality measures only.
Quality measures (walking rows = not settling; recorded only): smoothness = mean |a_t - a_(t-1)| over consecutive walking rows of
one episode (mean over the 12 joints), effort = mean |a| (policy action, mean over joints), sway = RMS of roll and pitch rates
(proprio 3:5, rad/s), tracking = mean |v_x - command_x| (proprio 0, m/s).
Usage (simdist image): d118_quality.py reset OLD NEW  |  d118_quality.py switch SWLOGS SWITCH.txt"""
import os
import sys
from pathlib import Path

import numpy as np

LIMIT = 0.25


OLD, NEW = os.environ.get("D118_OLD", "107"), os.environ.get("D118_NEW", "118")  # design labels of the two arms (design 120 sets them)

def rows(d, s, start):
    with np.load(Path(d) / s / "observations.npz") as o:
        a, p, c, e = o["actions"], o["proprio"], o["commands"], o["episode"]
        walk = ~o["settling"].astype(bool)
        fall = o["fall_after"].astype(bool) & walk
    keep = np.zeros(len(a), bool)
    keep[max(start, 0):] = True
    w = walk & keep
    pair = w[1:] & w[:-1] & (e[1:] == e[:-1])
    da = np.abs(np.diff(a, axis=0))[pair]
    return dict(da=da, a=np.abs(a[w]), sway=p[w, 3:5], track=np.abs(p[w, 0] - c[w, 0]), falls=int(fall[keep].sum()), n=int(w.sum()))


def merge(parts):
    out = {k: np.concatenate([x[k] for x in parts]) for k in ("da", "a", "sway", "track")}
    out["falls"] = sum(x["falls"] for x in parts)
    out["n"] = sum(x["n"] for x in parts)
    return out


def quality(m):
    if m["n"] == 0:
        return "-|-|-|-"
    return (f"{m['da'].mean():.3f}|{m['a'].mean():.3f}|{np.sqrt((m['sway'] ** 2).mean()):.3f}|{m['track'].mean():.3f}")


def main():
    mode = sys.argv[1]
    cells = {}
    if mode == "reset":
        arms = []
        for root in sys.argv[2:4]:
            cells = {}
            for d in sorted(Path(root).glob("t??0_[n0]_*")):
                if not (d / "finished.txt").exists():
                    continue
                leg, c = d.name[1:3], d.name.split("_")[1]
                cells.setdefault((leg, c), {})[d.name] = merge([rows(d, "s03", 0), rows(d, "s06", 0)])
            arms.append(cells)
        old, new = arms
        print(f"|다리 · 조건|로그|리셋부터 걷기 낙상 평균 [최대]: 설계 {OLD} 선생 → 설계 {NEW} 선생|낙상 없음: {OLD} → {NEW}|")
        print("|---|---:|---:|---:|")
        ok = len(old) == 8 and set(old) == set(new)
        for k in sorted(new):
            assert set(old.get(k, {})) == set(new[k]), k
            fo = [old[k][n]["falls"] for n in sorted(new[k])]
            fn = [new[k][n]["falls"] for n in sorted(new[k])]
            ok &= bool(np.mean(fn) <= np.mean(fo) + LIMIT)
            print(f"|{k[0]} · {k[1]}|{len(fn)}|{np.mean(fo):.2f} [{max(fo)}] → {np.mean(fn):.2f} [{max(fn)}]|"
                  f"{np.mean([x == 0 for x in fo]):.0%} → {np.mean([x == 0 for x in fn]):.0%}|")
        print("\n|다리 · 조건|선생|부드러움 Δa|노력 a|흔들림 (rad/s)|속도 오차 (m/s)|")
        print("|---|---|---:|---:|---:|---:|")
        for k in sorted(new):
            for tag, arm in ((OLD, old), (NEW, new)):
                print(f"|{k[0]} · {k[1]}|{tag}|{quality(merge(list(arm[k].values())))}|")
        print(f"\nP {'만족' if ok else '불만족'}")
    elif mode == "switch":
        sw = Path(sys.argv[2])
        for line in open(sys.argv[3]):
            if not line.strip():
                continue
            name, leg, s03, s06 = line.split()
            d = sw / f"sw_{name}"
            s03, s06 = int(s03), int(s06)
            parts = [rows(d, "s06", max(s06, 0))]
            if s03 >= 0:
                parts.insert(0, rows(d, "s03", s03))
            k = tuple(name.split("_")[:2])
            cells.setdefault(k, []).append(merge(parts))
        print("|다리 · 조건|바꾼 로그|바꾼 뒤 걷기 행|부드러움 Δa|노력 a|흔들림 (rad/s)|속도 오차 (m/s)|")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for k in sorted(cells):
            m = merge(cells[k])
            print(f"|{k[0]} · {k[1]}|{len(cells[k])}|{m['n']}|{quality(m)}|")
    else:
        sys.exit(f"bad mode {mode}")


if __name__ == "__main__":
    main()
