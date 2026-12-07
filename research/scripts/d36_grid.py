"""Fit a shared torque cap on two speed logs with episode-held-out latent loss."""
import argparse
import json
from pathlib import Path

import numpy as np


GRID = tuple(i / 100 for i in range(30, 101, 5))
WEIGHTS = np.array([1.0, 0.5, 0.25])


def window_split(episode, settling, history, horizon):
    width = history + horizon + 1
    anchors, held_out = [], []
    for ep in np.unique(episode):
        active = np.flatnonzero((episode == ep) & ~settling)
        for segment in np.split(active, np.flatnonzero(np.diff(active) != 1) + 1):
            if len(segment) < width:
                continue
            selected = np.arange(segment[0], segment[-1] - width + 2, 10) + history
            anchors.extend(selected)
            held_out.extend([int(ep) % 10 in (2, 5, 8)] * len(selected))
    return np.asarray(anchors, int), np.asarray(held_out, bool)


def score_log(log, model_cfg, predict):
    ds = model_cfg["model"]["dataset"]
    history, horizon = ds["history_length"], ds["prediction_length"]
    with np.load(log) as f:
        prop, ext, action, cmd = (f[k] for k in ("proprio", "extero", "actions", "commands"))
        ep, settling = f["episode"], f["settling"]
    anchors, held = window_split(ep, settling, history, horizon)
    if not held.any() or held.all():
        raise ValueError(f"{log}: no usable train/held-out split with the fixed episode assignment")
    sections = {}
    offset = 0
    for field in model_cfg["system"]["proprio_obs"]["types"]:
        sections[field["name"]] = slice(offset, offset + field["dim"])
        offset += field["dim"]
    q, dq = prop[:, sections["joint_pos"]], prop[:, sections["joint_vel"]]
    torque = 25.0 * (0.25 * action - q) - 0.5 * dq
    losses = np.empty((len(GRID), len(anchors)))
    for row, alpha in enumerate(GRID):
        if alpha == 1.0:
            equivalent = action
        else:
            cap = 23.7 * alpha
            equivalent = (q + (np.clip(torque, -cap, cap) + 0.5 * dq) / 25.0) / 0.25
        for start in range(0, len(anchors), 32):
            subset = anchors[start:start+32]
            # A fixed batch size keeps the final batch from recompiling the model.
            batch = np.pad(subset, (0, 32 - len(subset)), mode="edge")
            hist = batch[:, None] + np.arange(-history, 1)
            future = batch[:, None] + np.arange(horizon + 1)
            targets = future[:, 1:4]
            x = {"proprio_obs_hist": prop[hist], "extero_obs": ext[batch],
                 "acts_hist": equivalent[hist[:, :-1]], "fut_acts": equivalent[future[:, :-1]],
                 "fut_cmds": cmd[future]}
            step_mse = np.asarray(predict(x, prop[targets], ext[targets]))[:len(subset)]
            losses[row, start:start+len(subset)] = step_mse @ WEIGHTS
    if not np.isfinite(losses).all():
        raise ValueError(f"nonfinite losses for {log}")
    return {
        "train_episodes": np.unique(ep[anchors[~held]]).tolist(),
        "heldout_episodes": np.unique(ep[anchors[held]]).tolist(),
        "train_windows": int((~held).sum()), "heldout_windows": int(held.sum()),
        "train_loss": losses[:, ~held].mean(1).tolist(),
        "heldout_loss": losses[:, held].mean(1).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speed03", type=Path)
    parser.add_argument("speed06", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import jax
    import jax.numpy as jnp
    from simdist.utils import paths
    from simdist.utils.model import load_model_from_ckpt

    ckpt = Path(paths.get_model_checkpoints_dir()) / "go1_paper"
    model, cfg, step = load_model_from_ckpt(str(ckpt), 368920)

    @jax.jit
    def predict(x, prop, ext):
        y = model.scaler.scale({"proprio_obs": prop, "extero_obs": ext})
        z = model.encode_latent(y["proprio_obs"].reshape(-1, prop.shape[-1]),
                                y["extero_obs"].reshape(-1, ext.shape[-1]), deterministic=True)
        pred = model(x, deterministic=True)["latents"][:, :3]
        return jnp.mean((pred - z.reshape(pred.shape)) ** 2, axis=-1)

    scores = {v: score_log(log, cfg, predict) for v, log in (("0.3", args.speed03), ("0.6", args.speed06))}
    train = np.mean([s["train_loss"] for s in scores.values()], axis=0)
    held = np.mean([s["heldout_loss"] for s in scores.values()], axis=0)
    index = int(np.flatnonzero(train == train.min())[-1])
    result = {"checkpoint_step": step, "grid": GRID, "by_speed": scores, "pooled_train_loss": train.tolist(),
              "pooled_heldout_loss": held.tolist(), "estimated_alpha": GRID[index],
              "heldout_ratio": float(held[index] / held[-1])}
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        temporary = args.output.with_suffix(".partial")
        temporary.write_text(encoded + "\n")
        temporary.replace(args.output)
    else:
        print(encoded)


if __name__ == "__main__":
    main()
