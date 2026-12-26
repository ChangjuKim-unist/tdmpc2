"""Design 66 copy of d54_validate.py: with D66_DELAY=1 the executed joint target is checked against the previous commanded
action (the simulator's one-step delay line, emptied at reset). Otherwise as design 54 (leg-fault stiffness accepted). Validate and summarize a paired 50 Hz log and physics trace without Isaac or JAX."""
import argparse
import json
from pathlib import Path

import numpy as np


def validate(directory, alpha):
    with np.load(directory / "observations.npz") as obs, np.load(directory / "physics.npz") as phy:
        time = obs["time_s"]
        n = len(time)
        dt = 0.02
        physics_time = phy["time_s"]
        if set(obs.files) != {"proprio", "extero", "actions", "commands", "time_s",
                              "episode", "settling", "reset_after", "fall_after"}:
            raise ValueError("unexpected estimator log schema")
        if not np.allclose(time, np.arange(n) * dt) or physics_time.shape != (n, 4):
            raise ValueError("control or physics time grid differs from the Go1 configuration")
        np.testing.assert_allclose(physics_time, time[:, None] + np.arange(4) * dt / 4)
        for name in obs.files:
            if obs[name].shape[0] != n or not np.isfinite(obs[name]).all():
                raise ValueError(f"invalid shape or non-finite data in {name}")
        np.testing.assert_array_equal(np.diff(obs["episode"]), obs["reset_after"][:-1])
        for name, columns in (("actions", 12), ("commands", 3), ("proprio", 35), ("extero", 315)):
            if obs[name].shape != (n, columns):
                raise ValueError(f"Go1 {name} shape mismatch")
        for key in ("q", "dq", "target_rad", "raw_nm", "nominal_nm", "applied_nm"):
            if phy[key].shape != (n, 4, 12) or not np.isfinite(phy[key]).all():
                raise ValueError(f"invalid motor trace: {key}")
        target = phy["target_rad"]
        # The offline probe uses these nominal servo constants and checkpoint feature order.
        # Design 54: the one-leg fault of D53_LEG ("LEG:k") lowers K_p on that leg's three joints (JOINT_NAMES order).
        import os
        import leg_fault
        spec = os.environ.get("D53_LEG")
        stiff = 25.0 * (leg_fault.gain_vector(*(lambda p: (p[0], float(p[1])))(spec.split(":"))) if spec else np.ones(12))
        for field, expected_value in (("stiffness", stiff), ("damping", 0.5),
                                      ("action_scale", 0.25), ("nominal_limit_nm", 23.7)):
            np.testing.assert_allclose(phy[field], expected_value, atol=1e-5)
        np.testing.assert_allclose(obs["proprio"][:, 9:21], phy["q"][:, 0] - phy["action_offset"], atol=1e-5)
        np.testing.assert_allclose(obs["proprio"][:, 21:33], phy["dq"][:, 0], atol=1e-5)
        # Design 66: with D66_NUISANCE delay=1 the executed target is the previous commanded action (zero after a reset).
        executed = obs["actions"]
        delay = int(os.environ.get("D66_DELAY", "0"))
        same = np.r_[False, obs["episode"][1:] == obs["episode"][:-1]]
        if delay:
            assert delay == 1, delay
            executed = np.where(same[:, None], np.r_[np.zeros((1, 12), executed.dtype), executed[:-1]], 0.0)
        # Design 134: fractional delay f (D66_NUISANCE delay=k+f): executed = (1 - f) x delayed + f x the delayed action before it.
        import d66_nuisance
        frac = float(d66_nuisance.parse(os.environ.get("D66_NUISANCE", "")).get("act_delay_frac", 0.0))
        if frac:
            before = np.where(same[:, None], np.r_[np.zeros((1, 12), executed.dtype), executed[:-1]], 0.0)
            executed = (1.0 - frac) * executed + frac * before
        expected = executed * phy["action_scale"] + phy["action_offset"]
        np.testing.assert_allclose(target, np.broadcast_to(expected[:, None], target.shape), atol=1e-5)
        raw = phy["stiffness"] * (target - phy["q"]) - phy["damping"] * phy["dq"]
        np.testing.assert_allclose(phy["raw_nm"], raw, rtol=1e-5, atol=2e-5)
        limit = float(phy["nominal_limit_nm"]) * alpha
        nominal, applied = phy["nominal_nm"], phy["applied_nm"]
        np.testing.assert_allclose(applied, np.clip(nominal, -limit, limit), rtol=1e-5, atol=2e-5)
        active = ~obs["settling"]
        if not active.any():
            raise ValueError("no controlled ticks after reset settling")
        # Windows use H historical actions, H+1 observations and K subsequent transitions.
        # Exclude stabilization and transitions crossing a reset, even if it was a timeout.
        span = 25 + 3 + 1
        count = 0
        if n >= span:
            excluded = np.r_[0, np.cumsum(~active)]
            valid = excluded[span:] == excluded[:-span]
            count = np.count_nonzero(valid & (obs["episode"][span-1:] == obs["episode"][:n-span+1]))
        return dict(control_ticks=n, physics_ticks=n * 4, active_seconds=float(active.sum() * dt),
                    falls=int(obs["fall_after"].sum()), resets=int(obs["reset_after"].sum()),
                    active_falls=int(obs["fall_after"][active].sum()),
                    valid_identification_windows=int(count),
                    cap_active_joint_fraction=float((np.abs(nominal[active] - applied[active]) > 1e-4).mean()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    alpha = json.loads((args.directory / "summary.json").read_text())["alpha"]
    print(json.dumps(validate(args.directory, alpha), indent=2))
