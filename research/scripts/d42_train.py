"""Fit only the Go1 latent transition to each fixed fault log, with optional nominal replay."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from simdist.utils import paths
from simdist.utils.model import load_model_from_ckpt


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def load_log(directory):
    path = directory / "observations.npz"
    with np.load(path) as data:
        episode, active = data["episode"], ~data["settling"]
        seq = np.arange(25, len(episode)-25)
        # Episode IDs increase at reset and active steps are contiguous in each episode.
        seq = seq[active[seq-25] & active[seq+25] & (episode[seq-25] == episode[seq+25])]
        state = tuple(data[key] for key in ("proprio", "extero", "commands", "actions"))
    assert len(seq) > 0
    return state, seq, file_hash(path)


def sample(log, n, rng):
    (p, e, c, a), seq, _ = log
    idx = rng.choice(seq, n)
    hist = idx[:, None] + np.arange(-25, 1)
    fut = idx[:, None] + np.arange(26)
    target = fut[:, 1:4]
    return dict(proprio_obs_hist=p[hist], extero_obs=e[idx], acts_hist=a[hist[:, :-1]],
                fut_acts=a[fut[:, :-1]], fut_cmds=c[fut]), p[target], e[target]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ft", "mixed"])
    parser.add_argument("log_id", type=int)
    args = parser.parse_args()
    dirs = [Path("/fault/s03"), Path("/fault/s06")]
    if args.arm == "mixed":
        dirs += [Path("/slow"), Path("/fast")]
    logs = [load_log(d) for d in dirs]
    model, _, source_step = load_model_from_ckpt(str(Path(paths.get_model_checkpoints_dir())/"go1_paper"), 368920)
    select = nnx.All(nnx.Param, nnx.PathContains("dynamics"))
    graph, weights, frozen = nnx.split(model, select, ...)
    assert set(weights.keys()) == {"dynamics"}
    optimizer = optax.adam(2e-5)
    opt_state = optimizer.init(weights)

    def loss(params, fixed, x, p, e):
        m = nnx.merge(graph, params, fixed)
        y = m.scaler.scale(dict(proprio_obs=p, extero_obs=e))
        z = m.encode_latent(y["proprio_obs"].reshape(-1, p.shape[-1]),
                            y["extero_obs"].reshape(-1, e.shape[-1]), deterministic=True)
        pred = m(x, deterministic=True)["latents"][:, :3]
        mse = jnp.mean((pred - z.reshape(pred.shape))**2, axis=-1)
        return jnp.mean(mse @ jnp.array([1., .5, .25]))

    @jax.jit
    def update(params, fixed, state, x, p, e):
        error, grad = jax.value_and_grad(loss)(params, fixed, x, p, e)
        step, state = optimizer.update(grad, state, params)
        return optax.apply_updates(params, step), state, error

    rng = np.random.default_rng(42)
    history = []
    for i in range(500):
        samples = [sample(log, 32//len(logs), rng) for log in logs]
        x, p, e = jax.tree.map(lambda *a: np.concatenate(a), *samples)
        weights, opt_state, score = update(weights, frozen, opt_state, x, p, e)
        if i % 100 == 0 or i == 499:
            error = float(score)
            assert np.isfinite(error)
            history.append([i, error])
            print(i, error, flush=True)
    m = nnx.merge(graph, weights, frozen)
    state = jax.tree.map(np.asarray, nnx.state(m.dynamics, nnx.Param).to_pure_dict())
    assert any(np.any(a != b) for a,b in zip(jax.tree.leaves(state),jax.tree.leaves(nnx.state(model.dynamics,nnx.Param).to_pure_dict())))
    out = Path("/work")
    temp = out/"dynamics.partial"
    with temp.open("wb") as f:
        pickle.dump(state, f)
    temp.replace(out/"dynamics.pkl")
    meta = dict(arm=args.arm, log_id=args.log_id, base_step=source_step, update_steps=500,
                trainable=["dynamics"], per_source_batch=32//len(logs), source_dirs=list(map(str,dirs)),
                input_hashes=[d[2] for d in logs], windows=[len(d[1]) for d in logs],
                saved_sha256=file_hash(out/"dynamics.pkl"), sampled_losses=history)
    (out/"training.json").write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
