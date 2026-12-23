"""Design 118 (offline, numpy): per-leg banks of student leg-paralysis walking states for the teachers' continued training.
From every student log LOGDIR/leg{LEG}0_{cond}_{seed} (both speed slots) it keeps the walking rows (settling False) within the first
WINDOW walking seconds of each slot (default 8 s; the design-112 decisions came at 1.5-6 s) whose projected gravity z <= GZ (default
-0.75, tilt under about 41 degrees), and stores per row: joint positions and velocities (physics.npz, last substep, joint order and
names as logged), body-frame base linear and angular velocity and projected gravity (proprio, noise-free in these logs), the gait
phase step (0-24, from cos/sin phase, period 25 steps), and a base height from Go1 leg kinematics: the lowest foot (radius 0.02 m)
touches flat ground given the joint angles and the roll/pitch implied by the projected gravity (Unitree Go1 geometry: hip at
(+-0.1881, +-0.04675, 0), thigh offset +-0.08 m sideways, thigh and calf 0.213 m).
Output OUT_DIR/bank_{LEG}.npz with arrays q, dq, v_b, w_b, g_b, phase, z, cond (0 = no nuisance, 1 = nuisance), src (log index),
names (log names), joint_names; prints per-leg row counts and quantiles.
Usage (simdist image): d118_bank.py OUT_DIR LOGDIR:PATTERN[,PATTERN...] ..."""
import sys
from pathlib import Path

import numpy as np

WINDOW, GZ, PERIOD = 8.0, -0.75, 25
LEGS = ("FR", "FL", "RR", "RL")
HIP = {"FR": (0.1881, -0.04675), "FL": (0.1881, 0.04675), "RR": (-0.1881, -0.04675), "RL": (-0.1881, 0.04675)}
SIDE = {"FR": -0.08, "FL": 0.08, "RR": -0.08, "RL": 0.08}
L1 = L2 = 0.213
FOOT = 0.02


def feet(q, names):
    """Foot positions in the trunk frame, (N, 4, 3), from joint angles q (N, 12) in the logged joint order."""
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for leg in LEGS:
        h, t, c = (q[:, idx[f"{leg}_{j}_joint"]] for j in ("hip", "thigh", "calf"))
        x = -L1 * np.sin(t) - L2 * np.sin(t + c)
        z = -L1 * np.cos(t) - L2 * np.cos(t + c)
        y = np.full_like(x, SIDE[leg])
        y2, z2 = y * np.cos(h) - z * np.sin(h), y * np.sin(h) + z * np.cos(h)
        out.append(np.stack([x + HIP[leg][0], y2 + HIP[leg][1], z2], -1))
    return np.stack(out, 1)


def roll_pitch(g):
    """Roll and pitch (Isaac Lab quat_from_euler_xyz convention, R = Rz Ry Rx) from the body-frame projected gravity."""
    pitch = np.arcsin(np.clip(g[:, 0], -1, 1))
    roll = np.arctan2(-g[:, 1], -g[:, 2])
    return roll, pitch


def height(q, names, g):
    roll, pitch = roll_pitch(g)
    p = feet(q, names)
    # world z of a body point with yaw 0: (Ry(pitch) Rx(roll) p)_z = -sin(pitch) x + cos(pitch) sin(roll) y + cos(pitch) cos(roll) z
    zw = (-np.sin(pitch)[:, None] * p[..., 0] + (np.cos(pitch) * np.sin(roll))[:, None] * p[..., 1]
          + (np.cos(pitch) * np.cos(roll))[:, None] * p[..., 2])
    return -zw.min(1) + FOOT


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    dirs = []
    for spec in sys.argv[2:]:
        root, pats = spec.split(":")
        dirs += sorted({x for p in pats.split(",") for x in Path(root).glob(p) if x.is_dir() and (x / "finished.txt").exists()})
    bank = {leg: {k: [] for k in ("q", "dq", "v_b", "w_b", "g_b", "phase", "z", "cond", "src")} for leg in LEGS}
    names, jn = [], None
    for d in dirs:
        g0 = d.name.split("_")[0]
        assert g0.startswith("leg") and g0.endswith("0") and g0[3:5] in LEGS, d.name
        leg, cond = g0[3:5], d.name.split("_")[1]
        names.append(str(d))
        for s in ("s03", "s06"):
            if not (d / s / "observations.npz").exists():
                continue
            with np.load(d / s / "observations.npz") as o, np.load(d / s / "physics.npz") as p:
                P, walk = o["proprio"], ~o["settling"].astype(bool)
                q, dq = p["q"][:, -1], p["dq"][:, -1]
                j = [str(x) for x in p["joint_names"]]
            jn = jn or j
            assert j == jn, (d, j)
            keep = walk & (np.cumsum(walk) <= WINDOW * 50) & (P[:, 8] <= GZ)
            ph = np.round(np.arctan2(P[:, 34], P[:, 33]) / (2 * np.pi) * PERIOD).astype(int) % PERIOD
            B = bank[leg]
            B["q"].append(q[keep]); B["dq"].append(dq[keep])
            B["v_b"].append(P[keep, 0:3]); B["w_b"].append(P[keep, 3:6]); B["g_b"].append(P[keep, 6:9])
            B["phase"].append(ph[keep]); B["z"].append(height(q[keep], j, P[keep, 6:9]))
            B["cond"].append(np.full(int(keep.sum()), int(cond == "n"))); B["src"].append(np.full(int(keep.sum()), len(names) - 1))
    for leg in LEGS:
        B = {k: np.concatenate(v) if v else np.zeros(0) for k, v in bank[leg].items()}
        n = len(B["z"])
        assert n > 0, leg
        np.savez_compressed(out / f"bank_{leg}.npz", names=np.array(names), joint_names=np.array(jn), **B)
        print(f"bank {leg}: {n} rows from {len(set(B['src'].tolist()))} logs (nuisance share {B['cond'].mean():.2f}); "
              f"z {np.percentile(B['z'], [5, 50, 95]).round(3)}, g_z {np.percentile(B['g_b'][:, 2], [5, 50, 95]).round(3)}, "
              f"v_x {np.percentile(B['v_b'][:, 0], [5, 50, 95]).round(2)}", flush=True)
    q0 = np.array([[0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5]])
    print("check: default-pose height (upright)", height(q0, jn, np.array([[0.0, 0.0, -1.0]])).round(3), flush=True)


if __name__ == "__main__":
    main()
