"""Design 106: the replay of d41_train.prepare (teacher-driven windows: student features, T future teacher actions, flags) built from
two recorded datasets, the cap teacher's (design 95, the dataset of R's recipe) and the leg teacher's (this design), both featurised
with the same BC student d39_student (design 95's, whose scaler is the cap dataset's), then concatenated in that order. The leg
dataset has its own scaler; only the student's scaler is used, so its scaler check is skipped. Usage: d106_replay.py CAP_DS LEG_DS"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from simdist.control.student_prior import StudentPrior
from simdist.utils import paths

WORK = Path("/work")


def windows(prior, dataset, check_scaler):
    directory = Path(paths.get_processed_data_dir(dataset, "go1", prior.H, prior.T))
    if check_scaler:
        assert prior.scaler == json.loads((directory / "scaler_params.json").read_text()), dataset

    def read(key):
        with h5py.File(directory / (key + ".hdf5")) as f:
            return f["data"][:]

    starts = read("start_idxs").reshape(-1).astype(int)
    prop, acts, cmds, flags = (read(k) for k in ("proprio_obs", "acts", "cmds", "expert_policy_flag"))
    flags = flags.reshape(-1)
    h, t, a = prior.H, prior.T, prior.A
    fx = np.empty((len(starts), prior.cfg["in_dim"]), np.float32)
    fy = np.empty((len(starts), t, a), np.float32)
    fm = np.empty((len(starts), t), np.float32)
    for i in range(0, len(starts), 512):
        s = starts[i:i + 512, None]
        dest = slice(i, i + len(s))
        target = s + h + np.arange(t)
        x = dict(proprio_obs_hist=prop[s + np.arange(h + 1)], acts_hist=acts[s + np.arange(h)], fut_cmds=cmds[s + h + np.arange(t + 1)])
        fx[dest] = np.asarray(prior.features(x, prior._sc))
        fy[dest] = (acts[target] - np.asarray(prior._sc["actions"][0])) / np.asarray(prior._sc["actions"][1])
        fm[dest] = np.cumprod(flags[target], axis=1)
    assert np.isfinite(fx).all() and np.isfinite(fy).all() and np.isfinite(fm).all()
    return fx, fy, fm, dict(dataset=dataset, steps=len(acts), windows=len(starts), valid_actions=int(fm.sum()))


def main():
    cap_ds, leg_ds = sys.argv[1], sys.argv[2]
    prior = StudentPrior("d39_student")
    parts = [windows(prior, cap_ds, True), windows(prior, leg_ds, False)]
    for k, name in enumerate(("features", "targets", "masks")):
        arr = np.concatenate([p[k] for p in parts])
        out = np.lib.format.open_memmap(WORK / (name + ".npy"), mode="w+", dtype=np.float32, shape=arr.shape)
        out[:] = arr
        out.flush()
    cap, leg = parts[0][3], parts[1][3]
    result = dict(dataset=f"{cap_ds}+{leg_ds}", steps=cap["steps"] + leg["steps"], windows=cap["windows"] + leg["windows"],
                  valid_actions=cap["valid_actions"] + leg["valid_actions"], cap=cap, leg=leg)
    print(f"D106 replay: cap {cap['windows']} windows ({cap_ds}), leg {leg['windows']} windows ({leg_ds})", flush=True)
    (WORK / "replay.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
