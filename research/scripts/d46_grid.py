"""Design 46: score one two-speed log on the extended cap grid 0.10-1.00 with the design-36 loss.

Writes the design-36 fields (restricted to the original 0.30-1.00 grid, for the fault-acceptance rule)
and the extended curves used by the simulation-calibrated estimator."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import d36_grid

EXTENDED = tuple(round(0.10 + 0.05 * i, 2) for i in range(19))
ORIGINAL = tuple(i / 100 for i in range(30, 101, 5))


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

    assert EXTENDED[-1] == 1.0 and len(EXTENDED) == 19
    d36_grid.GRID = EXTENDED
    model, cfg, step = load_model_from_ckpt(str(Path(paths.get_model_checkpoints_dir()) / "go1_paper"), 368920)

    @jax.jit
    def predict(x, prop, ext):
        y = model.scaler.scale({"proprio_obs": prop, "extero_obs": ext})
        z = model.encode_latent(y["proprio_obs"].reshape(-1, prop.shape[-1]),
                                y["extero_obs"].reshape(-1, ext.shape[-1]), deterministic=True)
        pred = model(x, deterministic=True)["latents"][:, :3]
        return jnp.mean((pred - z.reshape(pred.shape)) ** 2, axis=-1)

    scores = {v: d36_grid.score_log(log, cfg, predict) for v, log in (("0.3", args.speed03), ("0.6", args.speed06))}
    train = np.mean([s["train_loss"] for s in scores.values()], axis=0)
    held = np.mean([s["heldout_loss"] for s in scores.values()], axis=0)
    every = np.mean([(np.array(s["train_loss"]) * s["train_windows"] + np.array(s["heldout_loss"]) * s["heldout_windows"])
                     / (s["train_windows"] + s["heldout_windows"]) for s in scores.values()], axis=0)
    # Design-36 estimate and acceptance ratio on the original grid (ties go to the larger cap, as before).
    keep = np.array([any(abs(g - o) < 1e-9 for o in ORIGINAL) for g in EXTENDED])
    sub = np.flatnonzero(keep)
    index = int(sub[np.flatnonzero(train[sub] == train[sub].min())[-1]])
    wide = int(np.flatnonzero(train == train.min())[-1])
    result = {"checkpoint_step": step, "grid": EXTENDED, "by_speed": scores,
              "pooled_train_loss": train.tolist(), "pooled_heldout_loss": held.tolist(), "pooled_all_loss": every.tolist(),
              "ratio_curve": (every / every[-1]).tolist(),
              "estimated_alpha": EXTENDED[index], "heldout_ratio": float(held[index] / held[-1]),
              "extended_argmin": EXTENDED[wide]}
    encoded = json.dumps(result, indent=2, allow_nan=False)
    temporary = args.output.with_suffix(".partial")
    temporary.write_text(encoded + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    sys.exit(main())
