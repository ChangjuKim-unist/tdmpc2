"""Design 90 library: cap size from shortened logs, using the per-tick scores of d90_extract.py (numpy only).
Design 130: D130_DROP06 = path of a file with one log name per line (default empty = off). The s06 slot (1.2 m/s) of those logs counts
as not walked: no scored ticks, 0 walking seconds, 0 falls (cut, ticks, and so size, falls, decide and d100_identify.read). The slots
are separate simulation runs with the same seed, so this equals walking only the s03 slot (0.9 m/s) of those logs.
Design 132: D132_VOTE = k (default empty = off), used by Scores.decide_first (the first identification set in d100_identify.py; the
second set keeps Scores.decide). A fault class decided over several logs stands only if at least k of those logs, each decided alone
by the same rule (same T, replicate, dropped slots and thresholds), decide some fault class (any class but "none"); otherwise the
result is "none" (ticks and the undecided flag of the set decision are kept). Scores.faults counts those single-log faults."""
import os

import numpy as np

_D = os.environ.get("D130_DROP06", "")
DROP06 = {l.strip() for l in open(_D) if l.strip()} if _D else set()
VOTE = int(os.environ.get("D132_VOTE", "") or 0)  # design 132 per-log vote, 0 = off

KNOWN = 0.48
BLOCK, MIN_FAULT, MIN_NONE, MARGIN, ACCEPT = 50, 150, 250, 1.05, 0.98  # design-72 rule


def cls(h):
    return "none" if h == "none" else ("cap" if h.startswith("cap") else ("ALL" if h.startswith("ALL") else h[:2]))


class Scores:
    def __init__(self, path):
        with np.load(path) as z:
            self.z = {k: z[k] for k in z.files}
        self.caps, self.names = self.z["fine_caps"], [str(x) for x in self.z["coarse_names"]]
        self.logs = sorted({k.split("/")[0] for k in self.z if "/" in k})

    def cut(self, name, sp, T):
        """(log ticks kept, walking s, walking falls, settling falls) when the walk stops after T walking seconds (None = whole)."""
        if sp == "s06" and name in DROP06:  # design 130: slot not walked
            return 0, 0.0, 0, 0
        w = self.z[f"{name}/{sp}/walk"]
        end = len(w) if T is None else min(len(w), int(np.searchsorted(w, round(T * 50))) + 1)
        return end, w[end - 1] / 50, int(self.z[f"{name}/{sp}/fall"][end - 1]), int(self.z[f"{name}/{sp}/setfall"][end - 1])

    def ticks(self, name, sp, T):
        t = self.z[f"{name}/{sp}/tick"]
        if sp == "s06" and name in DROP06:  # design 130: slot not walked
            return np.zeros(len(t), bool)
        end = self.cut(name, sp, T)[0]
        return np.ones(len(t), bool) if T is None else t < end - 1  # the score of tick t reads t + 1

    def size(self, names, T, rep):
        J = sum(self.z[f"{n}/{s}/{rep}/fine"][self.ticks(n, s, T)].sum(0) for n in names for s in ("s03", "s06"))
        return float(self.caps[int(np.argmin(J))])

    def falls(self, names, T):
        c = [self.cut(n, s, T) for n in names for s in ("s03", "s06")]
        return sum(x[2] for x in c), sum(x[3] for x in c), sum(x[1] for x in c)

    def faults(self, names, T, rep):
        """Design 132: number of the logs whose single-log decision (decide) is a fault class."""
        return sum(self.decide([x], T, rep)[0] != "none" for x in names)

    def decide_first(self, names, T, rep):
        """Design 132: decide with the per-log vote (VOTE > 0): a fault class needs VOTE single-log faults, else "none"."""
        c, n, und = self.decide(names, T, rep)
        if VOTE and c != "none" and self.faults(names, T, rep) < VOTE:
            return "none", n, und
        return c, n, und

    def decide(self, names, T, rep):
        """Design-72 sequential class decision over the shortened walks in collection order."""
        fam, none = [cls(h) for h in self.names], self.names.index("none")
        cum, n = np.zeros(len(self.names)), 0
        for name in names:
            for s in ("s03", "s06"):
                X = self.z[f"{name}/{s}/{rep}/coarse"][self.ticks(name, s, T)]
                for i in range(0, len(X), BLOCK):
                    cum, n = cum + X[i:i + BLOCK].sum(0, dtype=np.float64), n + len(X[i:i + BLOCK])
                    b = int(np.argmin(cum))
                    r = cum[b] / cum[none]
                    if b != none and r < ACCEPT and n >= MIN_FAULT:
                        if min(cum[j] for j in range(len(cum)) if fam[j] != fam[b]) / cum[b] >= MARGIN:
                            return fam[b], n, False
                    elif n >= MIN_NONE and r >= ACCEPT:
                        return "none", n, False
        b = int(np.argmin(cum))
        return (fam[b] if b != none and cum[b] / cum[none] < ACCEPT else "none"), n, True

    def corrected(self, tests, offs, Ti, To, rep):
        raw, off = self.size(tests, Ti, rep), self.size(offs, To, rep) - KNOWN
        return round(raw - off, 2), raw, round(off, 2)
