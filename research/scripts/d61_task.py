"""Design 61: task-matched teacher training. The PPO (and record) environment uses the evaluation's straight-walking command:
a position-tracking feedback command (v_x = k_x (x_des - x), x_des advancing at the forward speed; y and yaw errors as in
WalkStraightCommand, gains 1 as in the evaluation task config), with the forward speed drawn per env from U(0.2, 0.8) at every
reset (the evaluation uses 0.3 and 0.6). The design-40 roll/pitch start variation (+-0.04 rad) is added to the training reset
ranges (the training ranges already cover the design-40 yaw and x/y velocity variation). Used only when D61_TASK=1."""
import torch
from isaaclab.utils import configclass
from simdist.rl import go2_mdp

SPEED = (0.2, 0.8)
ROLL_PITCH = 0.04


class TaskStraightCommand(go2_mdp.WalkStraightCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.speed = torch.empty(self.num_envs, device=self.device).uniform_(*SPEED)

    def reset(self, env_ids=None):
        extras = super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        self.speed[ids] = torch.empty(len(ids), device=self.device).uniform_(*SPEED)
        return extras

    def _update_command(self):
        self.x_des += self.speed * self._env.step_dt
        errors = self._compute_errors(range(self.num_envs))
        self.vel_command_b[:, 0] = self.cfg.kx * errors["x_error"]
        self.vel_command_b[:, 1] = self.cfg.ky * errors["y_error"]
        self.vel_command_b[:, 2] = self.cfg.kyaw * errors["yaw_error"]


@configclass
class TaskStraightCommandCfg(go2_mdp.WalkStraightCommandCfg):
    class_type: type = TaskStraightCommand


def apply(cfg):
    old = cfg.commands.base_velocity
    cfg.commands.base_velocity = TaskStraightCommandCfg(
        asset_name="robot", forward_vel=0.0, kx=1.0, ky=1.0, kyaw=1.0, debug_vis=False,
        ranges=go2_mdp.WalkStraightCommandCfg.Ranges(lin_vel_x=old.ranges.lin_vel_x, lin_vel_y=old.ranges.lin_vel_y,
                                                     ang_vel_z=old.ranges.ang_vel_z),
        resampling_time_range=(1000.0, 1000.0))
    pose = cfg.events.reset_base.params["pose_range"]
    for k in ("roll", "pitch"):
        lo, hi = pose.get(k, (0.0, 0.0))
        pose[k] = (min(lo, -ROLL_PITCH), max(hi, ROLL_PITCH))
    print(f"D61 task-matched training: straight feedback command, speed U{SPEED}, reset pose {pose}", flush=True)
    return cfg
