"""Design 54: identify a one-leg K_p fault from a two-speed Go1 log through the frozen world model.

Candidates: nominal, and each leg (FR, FL, RR, RL) with K_p scale 0, 0.25, 0.5, 0.75 (17 in all). For each candidate the logged
actions are mapped to the nominal-gain actions that produce the same torque (leg_fault.equivalent) and scored by the design-36
three-step latent loss on episode-split train and held-out windows. Estimate = train-loss argmin; acceptance ratio =
held-out loss of the estimate over that of the nominal candidate (design-36 rule)."""
import argparse
import json
from pathlib import Path

import numpy as np

import d36_grid
import leg_fault

KS = (0.0, 0.25, 0.5, 0.75)
CANDIDATES = [("nominal", 1.0)] + [(leg, k) for leg in leg_fault.LEGS for k in KS]


def score_log(log, model_cfg, predict):
    ds = model_cfg["model"]["dataset"]
    history, horizon = ds["history_length"], ds["prediction_length"]
    with np.load(log) as f:
        prop, ext, action, cmd = (f[k] for k in ("proprio", "extero", "actions", "commands"))
        ep, settling = f["episode"], f["settling"]
    anchors, held = d36_grid.window_split(ep, settling, history, horizon)
    if not held.any() or held.all():
        raise ValueError(f"{log}: no usable train/held-out split")
    sections, offset = {}, 0
    for field in model_cfg["system"]["proprio_obs"]["types"]:
        sections[field["name"]] = slice(offset, offset + field["dim"])
        offset += field["dim"]
    q, dq = prop[:, sections["joint_pos"]], prop[:, sections["joint_vel"]]
    losses = np.empty((len(CANDIDATES), len(anchors)))
    for row, (leg, k) in enumerate(CANDIDATES):
        equivalent = leg_fault.equivalent(action, q, dq, leg_fault.gain_vector(None if leg == "nominal" else leg, k))
        for start in range(0, len(anchors), 32):
            subset = anchors[start:start+32]
            batch = np.pad(subset, (0, 32 - len(subset)), mode="edge")
            hist = batch[:, None] + np.arange(-history, 1)
            future = batch[:, None] + np.arange(horizon + 1)
            targets = future[:, 1:4]
            x = {"proprio_obs_hist": prop[hist], "extero_obs": ext[batch], "acts_hist": equivalent[hist[:, :-1]],
                 "fut_acts": equivalent[future[:, :-1]], "fut_cmds": cmd[future]}
            step_mse = np.asarray(predict(x, prop[targets], ext[targets]))[:len(subset)]
            losses[row, start:start+len(subset)] = step_mse @ d36_grid.WEIGHTS
    if not np.isfinite(losses).all():
        raise ValueError(f"nonfinite losses for {log}")
    return {"train_windows": int((~held).sum()), "heldout_windows": int(held.sum()),
            "train_loss": losses[:, ~held].mean(1).tolist(), "heldout_loss": losses[:, held].mean(1).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speed03", type=Path)
    parser.add_argument("speed06", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import jax
    import jax.numpy as jnp
    from simdist.utils import paths
    from simdist.utils.model import load_model_from_ckpt

    model, cfg, step = load_model_from_ckpt(str(Path(paths.get_model_checkpoints_dir()) / "go1_paper"), 368920)

    @jax.jit
    def predict(x, prop, ext):
        y = model.scaler.scale({"proprio_obs": prop, "extero_obs": ext})
        z = model.encode_latent(y["proprio_obs"].reshape(-1, prop.shape[-1]), y["extero_obs"].reshape(-1, ext.shape[-1]), deterministic=True)
        pred = model(x, deterministic=True)["latents"][:, :3]
        return jnp.mean((pred - z.reshape(pred.shape)) ** 2, axis=-1)

    scores = {v: score_log(log, cfg, predict) for v, log in (("0.3", args.speed03), ("0.6", args.speed06))}
    train = np.mean([s["train_loss"] for s in scores.values()], axis=0)
    held = np.mean([s["heldout_loss"] for s in scores.values()], axis=0)
    index = int(np.argmin(train))
    leg, k = CANDIDATES[index]
    result = {"checkpoint_step": step, "candidates": CANDIDATES, "by_speed": scores, "pooled_train_loss": train.tolist(),
              "pooled_heldout_loss": held.tolist(), "estimated_leg": leg, "estimated_k": k,
              "heldout_ratio": float(held[index] / held[0]), "accepted": bool(leg != "nominal" and held[index] / held[0] < 1.0)}
    temporary = args.output.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({k2: result[k2] for k2 in ("estimated_leg", "estimated_k", "heldout_ratio", "accepted")}))


if __name__ == "__main__":
    main()
