"""Design 129: operator re-stand at every reset after the first (D129_RESTAND=1 in d107_vary_log.py and d112_switch_log.py).
The Go1 simulation env has no joint reset (SimDist Go2SimEnvCfg sets events.reset_robot_joints = None), so after a fall the robot is
put back with the joint angles it fell with. Healthy joints return to the standing pose under PD during the 25-tick post-reset hold,
but a leg at K_p 0 stays where it fell (design 125 student logs, unregistered: the first post-reset hold of a slot ends at a median
6-8 deg tilt in the rear-leg cells, every later one at 33-35 deg, and the next walking fall follows in most of them).
With this option the slot's first reset is unchanged and records the joint state it starts from (the event runs inside the first
env.reset(), before any physics step). Every later reset of a robot writes that joint state again with zero joint velocity, as an
operator who sets the robot down the way every slot starts. The root reset (and design 37's start variation) is unchanged.
install(batch) wraps batch.get_sim_env_cfg (as d37_eval.install_start_variation) and fills the empty reset_robot_joints slot."""
import torch

_STATE = {"q0": None, "count": 0, "printed": 0}


def restand(env, env_ids):
    robot = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if _STATE["q0"] is None:  # the first reset: record, do not write
        _STATE["q0"] = robot.data.joint_pos.clone()
        _STATE["seen"] = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    seen = _STATE["seen"]
    later = env_ids[seen[env_ids]]
    seen[env_ids] = True
    if len(later) == 0:
        return
    q = _STATE["q0"][later].clone()
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=later)
    _STATE["count"] += len(later)
    if _STATE["printed"] < 3:
        _STATE["printed"] += 1
        print(f"D129 re-stand: robots {later.tolist()} reset to the first-reset joint state {[round(float(x), 3) for x in q[0]]} "
              f"(re-stands so far {_STATE['count']})", flush=True)


def install(batch):
    from isaaclab.managers import EventTermCfg

    original = batch.get_sim_env_cfg

    def cfg(system):
        env_cfg = original(system)
        assert getattr(env_cfg.events, "reset_robot_joints", "missing") is None, "D129_RESTAND expects the empty joint reset slot"
        env_cfg.events.reset_robot_joints = EventTermCfg(func=restand, mode="reset", params={})
        return env_cfg

    batch.get_sim_env_cfg = cfg
    return True
