"""Unregistered look (design 115 result): are the fault-free false alarms at 0.998 / 1.05 / end (10 s) exactly the sets with the
falling log none_0_31107? Same draws as d102_dev.py (rng 102, M 2000), model F_V development scores of design 114.
Also: per log, the class a 6-log set gets when it is that log repeated is not meaningful, so instead each log's 1-log decision.
Usage (simdist image, from the design root): look_31107.py FREE.npz"""
import sys
import numpy as np
sys.path.insert(0, "scripts")
from d90_lib import Scores  # noqa: E402
from d102_dev import Steps  # noqa: E402

F = Scores(sys.argv[1])
SF, M = Steps(F), 2000
rng = np.random.default_rng(102)
G = ("none", "legFL0", "legRR0")
logs = {(g, c): sorted(n for n in F.logs if n.startswith(f"{g}_{c}_")) for g in G for c in "n0"}
fd = {(g, c): [list(rng.choice(logs[(g, c)], 6, replace=False)) for _ in range(M)] for g in G for c in "n0"}
for c in "n0":
    tab = {}
    for s in fd[("none", c)]:
        d = SF.decide(SF.run(s, 10), 0.998, 1.05, 10 ** 9)
        k = ("31107 in set" if "none_0_31107" in s else "31107 not in set", d != "none")
        tab[k] = tab.get(k, 0) + 1
    print(c, {f"{a} · {'false alarm' if b else 'none'}": v for (a, b), v in sorted(tab.items())})
for c in "n0":
    bad = []
    for n in logs[("none", c)]:
        d = SF.decide(SF.run([n], 10), 0.998, 1.05, 10 ** 9)
        if d != "none":
            bad.append((n, d))
    print(c, "single fault-free logs decided not none (one log, 10 s):", bad)
