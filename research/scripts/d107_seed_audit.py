"""Design 107 side task (등록 안 함): were the identification logs of designs 99-105 independent across seeds?

The Go1 simulation env has no reset randomization and no observation noise; the log seed reaches only the MPPI sampling. A deterministic
walker (student ensemble unit = SEED % 6, RL teacher) should therefore give the same log for every seed. For every cell (log name
without its seed) this script fingerprints each log by its proprio rows of both slots (exact bytes; all rows, or the first D107_ROWS)
and its walking/settling falls per slot, and counts distinct fingerprints. It also groups logs by walker unit (truth.txt walker field, unit SEED % 6 for
student ensembles) and checks whether logs of the same unit are identical. Read-only.
Usage: d107_seed_audit.py ROOT RUN...   (RUN = folder under ROOT with logs/, calib/ or tlogs/ (teacher-walked logs; unit column
then counts seed % 6, which is not the teacher index); e.g. d104/run)"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import os

ROWS = int(os.environ["D107_ROWS"]) if os.environ.get("D107_ROWS") else None  # None = all rows
# Design 112 (execution fix): D107_PARTIAL=1 also fingerprints slots that ended with incomplete.json (the collector ran out of control
# ticks before the requested walking time, e.g. rear-leg paralysis walks that fall often; the partial log is kept and used).
# Default off: such slots are skipped as before.
PARTIAL = os.environ.get("D107_PARTIAL") == "1"
PARTIAL_SEEN = []


def fingerprint(folder):
    h = hashlib.sha1()
    falls = []
    for slot in ("s03", "s06"):
        p = folder / slot / "observations.npz"
        s = folder / slot / "summary.json"
        if PARTIAL and not s.is_file() and (folder / slot / "incomplete.json").is_file():
            s = folder / slot / "incomplete.json"
            PARTIAL_SEEN.append(f"{folder.name}/{slot}")
        if not p.is_file() or not s.is_file():
            return None, None
        h.update(np.ascontiguousarray(np.load(p)["proprio"][:ROWS]).tobytes())
        j = json.loads(s.read_text())
        falls.append((int(j["active_falls"]), int(j["falls"]) - int(j["active_falls"])))
    return h.hexdigest()[:12], tuple(falls)


def walker(folder, seed):
    t = (folder / "truth.txt").read_text().split() if (folder / "truth.txt").is_file() else []
    w = t[5] if len(t) > 5 else "?"
    if "/" in w:  # student ensemble "MEMBERS/UNIT"
        return "student", w.rsplit("/", 1)[1]
    if w == "?" or w.replace(".", "").isdigit():
        return "planner?", str(seed)
    return w[:20], str(seed % 6)


def main():
    root = Path(sys.argv[1])
    print("|설계 · 폴더|칸|로그|서로 다른 궤적|walker|단위 수|같은 단위끼리 같은 로그|")
    print("|---|---|---:|---:|---|---:|---|")
    for run in sys.argv[2:]:
        for sub in ("logs", "calib", "tlogs"):
            base = root / run / sub
            if not base.is_dir():
                continue
            cells = defaultdict(list)
            for f in sorted(base.iterdir()):
                if f.is_dir() and (f / "finished.txt").is_file():
                    name, _, seed = f.name.rpartition("_")
                    if seed.isdigit():
                        cells[name].append((int(seed), f))
            for cell, items in sorted(cells.items()):
                fps, units, kinds = {}, defaultdict(set), set()
                for seed, f in items:
                    fp, falls = fingerprint(f)
                    if fp is None:
                        continue
                    fps[seed] = (fp, falls)
                    kind, unit = walker(f, seed)
                    kinds.add(kind)
                    units[unit].add(fp)
                distinct = len({v[0] for v in fps.values()})
                same = "예" if all(len(v) == 1 for v in units.values()) and len(units) < len(fps) else ("해당 없음" if len(units) == len(fps) else "아니오")
                print(f"|{run.split('/')[0]} · {sub}|{cell}|{len(fps)}|{distinct}|{','.join(sorted(kinds))}|{len(units)}|{same}|")
    if PARTIAL:
        print(f"partial slots counted (incomplete.json): {len(PARTIAL_SEEN)} {' '.join(PARTIAL_SEEN)}")


if __name__ == "__main__":
    main()
