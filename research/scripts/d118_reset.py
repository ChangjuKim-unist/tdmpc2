"""Design 118: start a share of the teacher's PPO resets from student leg-paralysis walking states (d118_bank.py banks).

After every reset (and after design 105's mixture draw), each reset environment independently, with probability D118_SHARE, is put
into a random bank row: root pose = env origin + default x/y, base height from the bank (leg kinematics), orientation = yaw drawn
U(-pi, pi) times the bank roll/pitch (from the projected gravity); root linear and angular velocity = R times the bank body-frame
velocities; joint positions and velocities from the bank (mapped by joint name). Its episode counter is set to 25 + the bank phase
step, so the gait phase observation matches the bank row and design 62's 25-step post-reset hold does not apply (the teacher takes
over a walking robot, as at a switch). Other resets are untouched.
Environment: D118_BANK (bank_LEG.npz path), D118_SHARE (default 0.5), D118_SEED (default 118). attach(env) after d105_mix.attach.
A one-time check after the first env step compares the simulated projected gravity and base height of bank rows with the bank."""
import math
import os

import numpy as np

STATS = {"resets": 0, "bank": 0, "checked": 0}


def attach(env):
    import torch
    from isaaclab.utils import math as mu

    path = os.environ["D118_BANK"]
    share = float(os.environ.get("D118_SHARE", "0.5"))
    gen = np.random.default_rng(int(os.environ.get("D118_SEED", "118")))
    with np.load(path) as b:
        B = {k: b[k] for k in b.files}
    robot = env.scene["robot"]
    dev = robot.device
    order = [list(B["joint_names"]).index(n) for n in robot.joint_names]  # bank column for each sim joint
    T = {k: torch.as_tensor(B[k], dtype=torch.float32, device=dev) for k in ("q", "dq", "v_b", "w_b", "g_b", "z")}
    T["q"], T["dq"] = T["q"][:, order], T["dq"][:, order]
    phase = torch.as_tensor(B["phase"], dtype=torch.long, device=dev)
    n = len(B["z"])
    pending = {}
    original_reset = env._reset_idx

    def reset_idx(env_ids, *args, **kwargs):
        out = original_reset(env_ids, *args, **kwargs)
        ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=dev)
        ids = ids.to(dev).long()
        STATS["resets"] += len(ids)
        pick = torch.as_tensor(gen.random(len(ids)) < share, device=dev)
        rows = ids[pick]
        if len(rows) == 0:
            return out
        k = torch.as_tensor(gen.integers(n, size=len(rows)), device=dev)
        g = T["g_b"][k]
        pitch = torch.asin(torch.clamp(g[:, 0], -1.0, 1.0))
        roll = torch.atan2(-g[:, 1], -g[:, 2])
        yaw = torch.as_tensor(gen.uniform(-math.pi, math.pi, len(rows)), dtype=torch.float32, device=dev)
        quat = mu.quat_from_euler_xyz(roll, pitch, yaw)
        pos = robot.data.default_root_state[rows, 0:3].clone() + env.scene.env_origins[rows]
        pos[:, 2] = T["z"][k]
        vel = torch.cat([mu.quat_apply(quat, T["v_b"][k]), mu.quat_apply(quat, T["w_b"][k])], -1)
        robot.write_root_pose_to_sim(torch.cat([pos, quat], -1), env_ids=rows)
        robot.write_root_velocity_to_sim(vel, env_ids=rows)
        robot.write_joint_state_to_sim(T["q"][k], T["dq"][k], env_ids=rows)
        env.episode_length_buf[rows] = 25 + phase[k]
        STATS["bank"] += len(rows)
        if STATS["checked"] < 3:
            pending["rows"], pending["g"], pending["z"] = rows, g, T["z"][k]
        if STATS["bank"] == len(rows) or STATS["resets"] // 200000 != (STATS["resets"] - len(ids)) // 200000:
            print(f"D118 bank resets {STATS['bank']} of {STATS['resets']} resets ({STATS['bank'] / max(1, STATS['resets']):.3f})", flush=True)
        return out

    env._reset_idx = reset_idx

    def step(action):
        out = type(env).step(env, action)  # class step looked up at call time (design 62's hold patches the class later)
        if pending and STATS["checked"] < 3:
            r = pending.pop("rows"); g = pending.pop("g"); z = pending.pop("z")
            alive = env.episode_length_buf[r] > 25  # not reset again in this step
            if bool(alive.any()):
                gs = robot.data.projected_gravity_b[r][alive]
                zs = robot.data.root_pos_w[r][alive][:, 2]
                print(f"D118 check {STATS['checked'] + 1}: {int(alive.sum())} bank rows one step later, projected gravity max |error| "
                      f"{float((gs - g[alive]).abs().max()):.3f}, base height error median {float((zs - z[alive]).median()):+.3f} "
                      f"max |error| {float((zs - z[alive]).abs().max()):.3f}", flush=True)
                STATS["checked"] += 1
        return out

    env.step = step
    print(f"D118 bank reset attached: {path}, {n} rows, share {share}, {env.num_envs} envs, joint order {order}", flush=True)
