"""Design 62: the evaluation's post-reset hold in teacher PPO training. simulate_batch applies zero action for the first
reset_steps = 25 steps (0.5 s) after every reset (default-pose joint targets), so a policy takes over from whatever state the
robot sagged into (with FL K_p = 0 the leg folds). Training had no such phase. With D62_HOLD=1 the training env's step replaces
the action by zero for every env whose episode_length_buf < 25, so the robot also sags and the policy starts from that state.
The policy's sampled action is still what RSL-RL stores for those steps (it has no effect on the environment). Off by default."""
import torch

HOLD = 25
STATS = {"steps": 0, "held": 0}


def install(steps=HOLD):
    from isaaclab.envs import ManagerBasedRLEnv
    original = ManagerBasedRLEnv.step

    def step(self, action):
        hold = self.episode_length_buf < steps
        STATS["steps"] += int(hold.numel()); STATS["held"] += int(hold.sum())
        if STATS["steps"] in (hold.numel(), 1000 * hold.numel()):
            print(f"D62 hold: {STATS['held']}/{STATS['steps']} env-steps held so far", flush=True)
        action = torch.where(hold[:, None], torch.zeros_like(action), action)
        return original(self, action)

    ManagerBasedRLEnv.step = step
    print(f"D62 post-reset hold installed: zero action for the first {steps} steps of every episode", flush=True)
