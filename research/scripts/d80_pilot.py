"""Pre-registration pilot for design 80 (unregistered, existing simulation logs only, no new runs): does a held-out walk at a
KNOWN fault size measure the stage-2 size bias well enough to remove it?
Joint model: design-77/78 main calibration (nominal + cap 0.4 + all-joint K_p 0.75) per replicate (A, B) and condition (n, 0).
Offset walks (known size, not in the fit): design-77 logs cap48 (cap 0.48), all60 (all-joint K_p 0.60), legRL40 (RL K_p 0.40).
offset = stage-2 fine size of the offset walk (true class given) - known size. Test logs: design-78 cap37, cap43, all45,
legRR35, legFL15 and design-77 cap33, legFL10 (true class given; the class stage is not the question here).
corrected = size - offset, for each of the three offset walks of the same condition (3 x 3 pairs per kind, condition, replicate).
Usage (in the simdist image): d80_pilot.py C74 C75 L77 L78 OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d75_identify as E  # noqa: E402
import d77_identify as M  # noqa: E402
import d78_identify as T  # noqa: E402

KNOWN = {"cap48": ("cap", .48), "all60": ("ALL", .60), "legRL40": ("RL", .40)}
TEST = {"cap33": ("cap", .33), "cap37": ("cap", .37), "cap43": ("cap", .43), "all45": ("ALL", .45),
        "legRR35": ("RR", .35), "legFL15": ("FL", .15), "legFL10": ("FL", .10)}
FAMILY = {"cap": "cap48", "ALL": "all60", "RR": "legRL40", "FL": "legRL40"}


def main():
    c74, c75, l77, l78, out = (Path(x) for x in sys.argv[1:6])
    logs = E.test_logs([l77, l78])
    res = {}
    for rep in ("A", "B"):
        for cond in "n0":
            W, S = M.models(c74, c75, cond, rep)["main"]
            size = {}
            for name, c, recs in logs:
                kind = name.split("_")[0]
                if c != cond or (kind not in KNOWN and kind not in TEST):
                    continue
                cls, t = KNOWN.get(kind) or TEST[kind]
                folder = (l77 if (l77 / name).exists() else l78) / name
                size[name] = dict(kind=kind, cls=cls, true=t, size=T.stage2(W, S, recs, cls)["size"],
                                  falls=M.logs_falls(folder))
            offsets = {k: [(n, r["size"] - r["true"], r["falls"]) for n, r in size.items() if r["kind"] == k] for k in KNOWN}
            for kind, (cls, t) in TEST.items():
                tests = [r for r in size.values() if r["kind"] == kind]
                offs = offsets[FAMILY[cls]]
                raw = [r["size"] - t for r in tests]
                cor = [r["size"] - o - t for r in tests for _, o, _ in offs]
                res[f"{rep}_{cond}_{kind}"] = dict(raw=raw, corrected=cor, offsets=offs, offset_family=FAMILY[cls],
                                                   test_falls=[r["falls"] for r in tests])
                print(f"{rep} {cond} {kind:8s} raw {' '.join(f'{x:+.2f}' for x in raw)} | offsets ({FAMILY[cls]}) "
                      f"{' '.join(f'{o:+.2f}' for _, o, _ in offs)} | corrected |err| mean {np.mean(np.abs(cor)):.3f} "
                      f"max {np.max(np.abs(cor)):.2f} (raw mean {np.mean(np.abs(raw)):.3f}) test falls {[r['falls'] for r in tests]}", flush=True)
            for k, v in offsets.items():
                print(f"{rep} {cond} offset walk {k}: falls {[f for _, _, f in v]}", flush=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
