"""Continue the same deployable student on matched replay and queried actions."""
import argparse
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import h5py
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from simdist.control.student_prior import StudentPrior, students_dir
from simdist.utils import paths

WORK = Path("/work")
STUDY = Path("/study")


def digest(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def prepare(dataset):
    prior = StudentPrior("d39_student")
    directory = Path(paths.get_processed_data_dir(dataset, "go1", prior.H, prior.T))
    def read(key):
        with h5py.File(directory / (key + ".hdf5")) as f:
            return f["data"][:]
    starts = read("start_idxs").reshape(-1).astype(int)
    prop, acts, cmds, flags = (read(k) for k in ("proprio_obs", "acts", "cmds", "expert_policy_flag"))
    flags = flags.reshape(-1)
    assert prior.scaler == json.loads((directory / "scaler_params.json").read_text())
    total = len(starts)
    h, t, a = prior.H, prior.T, prior.A
    def out(name, shape):
        return np.lib.format.open_memmap(WORK / (name + ".npy"), mode="w+", dtype=np.float32, shape=shape)
    fx = out("features", (total, prior.cfg["in_dim"]))
    fy = out("targets", (total, t, a))
    masks = out("masks", (total, t))
    for i in range(0, total, 512):
        s = starts[i:i+512, None]
        dest = slice(i, i + len(s))
        target = s + h + np.arange(t)
        x = dict(proprio_obs_hist=prop[s + np.arange(h+1)], acts_hist=acts[s + np.arange(h)],
                 fut_cmds=cmds[s + h + np.arange(t+1)])
        fx[dest] = np.asarray(prior.features(x, prior._sc))
        fy[dest] = (acts[target] - np.asarray(prior._sc["actions"][0])) / np.asarray(prior._sc["actions"][1])
        masks[dest] = np.cumprod(flags[target], axis=1)
    for arr in (fx, fy, masks):
        arr.flush()
        assert np.isfinite(arr).all()
    result = dict(dataset=dataset, steps=len(acts), windows=total, valid_actions=int(masks.sum()))
    (WORK / "replay.json").write_text(json.dumps(result, indent=2))


def fit(arm, seed, round_no):
    replay = STUDY / "replay"
    x, y, mask = (np.load(replay / (k + ".npy"), mmap_mode="r") for k in ("features", "targets", "masks"))
    name = f"d41_{arm}_{seed}_r{round_no}"
    parent = "d39_student" if round_no == 1 else f"d41_{arm}_{seed}_r{round_no - 1}"  # design 58: previous round (r1 at round 2)
    prior = StudentPrior(parent)
    model = prior.model
    n = prior.cfg["in_dim"]
    xs, ys, pool = [], [], {}
    for r in range(1, round_no + 1):
        pooled = os.environ.get("D93_POOLED", "0") == "1"  # design 93: every round's labels come from all students together
        driver = str(seed) if arm == "dagger" and r >= 2 and not pooled else "shared"
        directory = STUDY / "collect" / arm / f"r{r}" / driver
        path = directory / "labels.npz"
        with np.load(path) as data:
            xs.append(data["features"].reshape(-1, n))
            ys.append(data["labels"].reshape(-1, prior.A))
        pool[str(directory.relative_to(STUDY))] = digest(path)
    new_x, new_y = np.concatenate(xs), np.concatenate(ys)
    new_y = (new_y - np.asarray(prior._sc["actions"][0])) / np.asarray(prior._sc["actions"][1])
    quota = int(os.environ.get("D58_QUOTA", "1024"))  # design 58: labels per env (default 1024 -> 6144 per round)
    envs = 2 * int(os.environ.get("D93_ENV_SEEDS", "3"))
    assert len(new_x) == round_no * envs * quota and new_x.shape[1] == x.shape[1]
    steps, half = int(os.environ.get("D58_STEPS", "1500")), 128  # design 58: fit steps per round (default 1500)
    optimizer = nnx.Optimizer(model, optax.adamw(optax.cosine_decay_schedule(1e-4, steps, alpha=0.1), weight_decay=1e-4))
    @nnx.jit
    def train_step(model, optimizer, inputs, target, flags, labels):
        def loss_fn(m):
            pred = m(inputs).reshape(-1, prior.T, prior.A)
            old = jnp.sum(((pred[:half] - target) * flags[:, :, None])**2) / (flags.sum() * prior.A + 1e-8)
            new = jnp.mean((pred[half:, 0] - labels)**2)
            return 0.5 * (old + new)
        loss, grad = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(grad)
        return loss
    rng = np.random.default_rng(np.random.SeedSequence([seed, round_no]))
    history = []
    for i in range(steps):
        old = rng.integers(len(x), size=half)
        new = rng.integers(len(new_x), size=half)
        loss = float(train_step(model, optimizer, np.concatenate([x[old], new_x[new]]), y[old], mask[old], new_y[new]))
        if not np.isfinite(loss):
            raise ValueError(f"nonfinite loss at step {i}")
        if i % 250 == 0 or i == steps-1:
            history.append([i, loss])
            print(i, loss, flush=True)
    base = Path(students_dir())
    target_dir = base / name
    temp = base / (name + ".partial")
    temp.mkdir(exist_ok=True)
    for file in ("config.json", "scaler_params.json"):
        shutil.copyfile(base / parent / file, temp / file)
    _, state = nnx.split(model)
    with (temp / "params.pkl").open("wb") as f:
        pickle.dump(state.to_pure_dict(), f)
    loaded = StudentPrior(temp.name)
    np.testing.assert_allclose(np.asarray(loaded.model(new_x[:4])), np.asarray(model(new_x[:4])), rtol=1e-6, atol=1e-6)
    if target_dir.exists():
        assert digest(target_dir / "params.pkl") == digest(temp / "params.pkl"), "existing checkpoint differs"
    else:
        temp.rename(target_dir)
    result = dict(arm=arm, seed=seed, round=round_no, parent=parent, name=name, history=history,
                  steps=steps, half_batch=half, old_windows=len(x), new_labels=len(new_x),
                  parent_sha256=digest(base / parent / "params.pkl"), params_sha256=digest(target_dir / "params.pkl"),
                  pool=pool)
    (WORK / "training.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="job", required=True)
    sub.add_parser("prepare").add_argument("dataset")
    f = sub.add_parser("fit")
    f.add_argument("arm", choices=["expert", "dagger"])
    f.add_argument("seed", type=int)
    f.add_argument("round", type=int, choices=range(1, 7))
    args = p.parse_args()
    if args.job == "prepare":
        prepare(args.dataset)
    else:
        fit(args.arm, args.seed, args.round)
