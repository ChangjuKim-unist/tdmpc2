"""One-leg servo-gain fault for Go1 simulation (the abstract's disabled leg: K_p scaled on one leg's three joints,
K_d fixed). Helpers shared by the leg designs. Observation and action order is Unitree's: FR, FL, RR, RL."""
import numpy as np

LEGS = ("FR", "FL", "RR", "RL")
OBS_IDX = {leg: [3 * i, 3 * i + 1, 3 * i + 2] for i, leg in enumerate(LEGS)}
KP, KD, SCALE, LIMIT = 25.0, 0.5, 0.25, 23.7


def gain_vector(leg, k):
    """Per-joint K_p scale in observation order (ones for a nominal robot: leg None; design 64: leg "ALL" = every joint)."""
    s = np.ones(12)
    if leg == "ALL":
        s[:] = k
    elif leg is not None:
        s[OBS_IDX[leg]] = k
    return s


def equivalent(action, q, dq, s, cap=1.0):
    """Nominal-gain action that yields the torque a robot with K_p scale s and torque cap would apply."""
    torque = s * KP * (SCALE * action - q) - KD * dq
    torque = np.clip(torque, -LIMIT * cap, LIMIT * cap)
    return (q + (torque + KD * dq) / KP) / SCALE


def actuator_idx(act, leg):
    if leg == "ALL":  # design 64: uniform gain loss on every joint
        return list(range(len(act.joint_names)))
    idx = [i for i, name in enumerate(act.joint_names) if name.startswith(leg + "_")]
    assert len(idx) == 3, (leg, act.joint_names)
    return idx


def set_leg_kp(act, leg, k, rows=None):
    """Absolute K_p on one leg (K_p = 25 k; leg "ALL" = every joint), other joints untouched; rows = environment indices (all if None)."""
    import torch
    idx = torch.as_tensor(actuator_idx(act, leg), device=act.stiffness.device)
    if rows is None:
        act.stiffness[:, idx] = KP * k
    else:
        r = torch.as_tensor(rows, device=act.stiffness.device, dtype=torch.long)
        act.stiffness[r[:, None], idx[None, :]] = KP * torch.as_tensor(k, device=act.stiffness.device, dtype=act.stiffness.dtype).reshape(-1, 1)
