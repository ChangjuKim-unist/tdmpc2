"""Design 86 identification: d85_identify.py with the true cap, the log-name tag and the seed bases from the environment
(D86_TRUE, e.g. 0.31 -> test logs cap31_*; D86_BASE_N, D86_BASE_0) and prefix D86_PREFIX_k{100 centre}; otherwise unchanged.
Design 85 identification: d80_identify.py with true cap 0.43 (test logs cap43_*), new seed bases (n 9000, 0 9100) and the
design-81 upward-skewed retraining range U(centre, centre + 0.10) (prefix d85_k{100 centre}); otherwise unchanged.
Design 80 identification: class from the design-72 sequential rule on the session's first log; size from the stage-2 fine
grid (design 78) over the session's three logs pooled (about 3 min of walking), minus the offset measured on three pooled
offset walks at the known cap 0.48 of the same condition (size(offset walks) - 0.48). Joint model: design-77 main calibration
(nominal + cap 0.4 + all-joint K_p 0.75), replicate A (judged; replicate B reported, not judged).
Sessions: cond n (design-66 nuisances, seeds 88xx) and 0 (none, 89xx), k = 1..3; test logs cap37_{c}_{base+10k+j},
offset logs cap48_{c}_{base+40+10k+j}, j = 1..3. Retraining centre = corrected size rounded to 0.01, range centre +- 0.02.
Usage (simdist image): d80_identify.py C74 C75 LOGDIR OUT.json RETRAIN.txt"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_pilot as D  # noqa: E402
import d72_identify as Q  # noqa: E402
import d75_identify as E  # noqa: E402
import d77_identify as M  # noqa: E402
import d78_identify as T  # noqa: E402

TRUE, KNOWN = float(os.environ["D86_TRUE"]), 0.48
TAG = f"cap{round(TRUE * 100):02d}"
BASE = {"n": int(os.environ["D86_BASE_N"]), "0": int(os.environ["D86_BASE_0"])}
PREFIX = os.environ["D86_PREFIX"]


def main():
    c74, c75, ldir, out, rfile = (Path(x) for x in sys.argv[1:6])
    logs = {n: recs for n, _, recs in E.test_logs([ldir])}
    H = D.hypotheses()
    res, centres = {}, []
    for cond, base in BASE.items():
        for k in (1, 2, 3):
            tests = [f"{TAG}_{cond}_{base + 10 * k + j}" for j in (1, 2, 3)]
            offs = [f"cap48_{cond}_{base + 40 + 10 * k + j}" for j in (1, 2, 3)]
            row = dict(cond=cond, tests=tests, offsets=offs,
                       falls_tests=[M.logs_falls(ldir / n) for n in tests], falls_offsets=[M.logs_falls(ldir / n) for n in offs])
            for rep in ("A", "B"):
                W, S = M.models(c74, c75, cond, rep)["main"]
                seq = Q.sequential(W, S, H, logs[tests[0]])
                cls = Q.cls(seq["decision"])
                raw = T.stage2(W, S, [x for n in tests for x in logs[n]], "cap")["size"]
                off = T.stage2(W, S, [x for n in offs for x in logs[n]], "cap")["size"] - KNOWN
                cor = round(raw - off, 2)
                row[rep] = dict(decision=seq["decision"], ticks=seq["ticks"], cls=cls, raw=raw, offset=round(off, 2),
                                corrected=cor, err=round(cor - TRUE, 2))
            a = row["A"]
            if a["cls"] == "cap":
                row.update(centre=a["corrected"], lo=round(a["corrected"], 2), hi=round(a["corrected"] + 0.10, 2),
                           prefix=f"{PREFIX}_k{round(a['corrected'] * 100):03d}")
                centres.append((row["lo"], row["hi"], row["prefix"]))
            res[f"{cond}{k}"] = row
            print(f"session {cond}{k}: A {a['decision']} ({a['ticks']} ticks) raw {a['raw']:.2f} offset {a['offset']:+.2f} -> "
                  f"{a['corrected']:.2f} (err {a['err']:+.2f}) | B {row['B']['decision']} {row['B']['corrected']:.2f} "
                  f"| falls tests {row['falls_tests']} offsets {row['falls_offsets']}", flush=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    rfile.write_text("".join(f"{lo:.2f} {hi:.2f} {p}\n" for lo, hi, p in sorted(set(centres))))


if __name__ == "__main__":
    main()
