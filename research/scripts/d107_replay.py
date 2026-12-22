"""Design 107: d106_replay.py with four leg teachers. The replay is design 95's cap teacher recording (all windows) plus every fourth
window of each per-leg teacher recording (FR, FL, RR, RL), all featurised with design 95's BC student, so the leg part is about as
large as the cap part. Usage: d107_replay.py CAP_DS LEG_DS...   (four leg datasets)"""
import json
import sys
from pathlib import Path

import numpy as np
from simdist.control.student_prior import StudentPrior

import d106_replay

WORK = Path("/work")


def main():
    cap_ds, leg_ds = sys.argv[1], sys.argv[2:]
    assert len(leg_ds) == 4, leg_ds
    prior = StudentPrior("d39_student")
    parts = [d106_replay.windows(prior, cap_ds, True)]
    for ds in leg_ds:
        fx, fy, fm, info = d106_replay.windows(prior, ds, False)
        keep = slice(None, None, 4)
        parts.append((fx[keep], fy[keep], fm[keep], dict(info, windows=len(fx[keep]), valid_actions=int(fm[keep].sum()), stride=4)))
    for k, name in enumerate(("features", "targets", "masks")):
        arr = np.concatenate([p[k] for p in parts])
        out = np.lib.format.open_memmap(WORK / (name + ".npy"), mode="w+", dtype=np.float32, shape=arr.shape)
        out[:] = arr
        out.flush()
    infos = [p[3] for p in parts]
    result = dict(dataset="+".join([cap_ds] + leg_ds), windows=sum(i["windows"] for i in infos),
                  valid_actions=sum(i["valid_actions"] for i in infos), parts=infos)
    print(f"D107 replay: cap {infos[0]['windows']} windows, legs {[i['windows'] for i in infos[1:]]} windows", flush=True)
    (WORK / "replay.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
