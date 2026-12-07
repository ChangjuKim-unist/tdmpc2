"""Smoke-test frozen SimDist latent predictions on recorded, uninterrupted Go1 windows."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    import jax
    import jax.numpy as jnp
    from simdist.utils import paths
    from simdist.utils.model import load_model_from_ckpt

    model, cfg, step = load_model_from_ckpt(str(Path(paths.get_model_checkpoints_dir()) / "go1_paper"), 368920)
    h = cfg["model"]["dataset"]["history_length"]
    t = cfg["model"]["dataset"]["prediction_length"]
    k = 3
    fields = {}
    offset = 0
    for field in cfg["system"]["proprio_obs"]["types"]:
        fields[field["name"]] = slice(offset, offset + field["dim"])
        offset += field["dim"]
    with np.load(args.observations, allow_pickle=False) as data:
        prop, ext = data["proprio"], data["extero"]
        action, cmd = data["actions"], data["commands"]
        ep, active = data["episode"], ~data["settling"]
    # Use genuine actions for the complete T-step forward pass, even though we score only K.
    width = h + t + 1
    if len(action) < width:
        raise ValueError(f"need at least {width} rows")
    continuous = np.lib.stride_tricks.sliding_window_view(active, width).all(1)
    starts = np.flatnonzero(continuous & (ep[width-1:] == ep[:len(ep)-width+1]))
    if len(starts) == 0:
        raise ValueError("no complete window within an active bout")
    # At most four windows suffice to validate the IO path; this command does not fit alpha.
    anchors = h + starts[np.linspace(0, len(starts) - 1, min(len(starts), 4), dtype=int)]
    past = anchors[:, None] + np.arange(-h, 1)
    future = anchors[:, None] + np.arange(t + 1)
    targets = future[:, 1:k+1]
    y = model.scaler.scale({"proprio_obs": prop[targets], "extero_obs": ext[targets]})
    target_latents = model.encode_latent(y["proprio_obs"].reshape(-1, prop.shape[-1]),
                                         y["extero_obs"].reshape(-1, ext.shape[-1]), deterministic=True)
    target_latents = target_latents.reshape(len(anchors), k, -1)

    @jax.jit
    def score(past_actions, future_actions):
        x = {"proprio_obs_hist": prop[past], "extero_obs": ext[anchors], "acts_hist": past_actions,
             "fut_acts": future_actions, "fut_cmds": cmd[future]}
        error = model(x, deterministic=True)["latents"][:, :k] - target_latents
        return jnp.mean(error ** 2, axis=(0, 2))

    # Go1 baseline uses a position target relative to the default joint angle.
    # That offset cancels when converting from relative joint angle back to normalized action.
    q = prop[:, fields["joint_pos"]]
    dq = prop[:, fields["joint_vel"]]
    scale, kp, kd, nominal_limit = 0.25, 25.0, 0.5, 23.7
    torque = kp * (scale * action - q) - kd * dq
    losses = {}
    for alpha in (1.0, 0.8, 0.6, 0.4):
        if alpha == 1.0:
            transformed = action
        else:
            clipped = np.clip(torque, -alpha * nominal_limit, alpha * nominal_limit)
            transformed = (q + (clipped + kd * dq) / kp) / scale
        values = np.asarray(score(transformed[past[:, :-1]], transformed[future[:, :-1]]))
        if not np.isfinite(values).all():
            raise ValueError("non-finite latent loss")
        losses[str(alpha)] = values.tolist()
    print(json.dumps({"checkpoint_step": step, "probe_windows": len(anchors),
                      "mse_by_prediction_step": losses}, indent=2))


if __name__ == "__main__":
    main()
