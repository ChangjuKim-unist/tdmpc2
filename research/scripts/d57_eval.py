"""Design 57: the PPO teachers act directly (policy.use_as=act, no planner) under the design-54 evaluation protocol on logs
36-41 with the FL K_p = 0 fault, to compare them with their distilled students. The teacher run and iteration come from
D57_RUN and D57_ITER (the job mounts the teacher's rl folder at SIMDIST_RL_DIR)."""
import os

import d54_eval as base

ARMS = ("teacher_orc240", "teacher_orc1000", "teacher_dr1000")
_configure = base.configure


def plan(arm, log):
    assert arm in ARMS
    return False, None, None, None


def configure(arm, log, guarded, name, gains, controller):
    inner = _configure(arm, log, guarded, name, gains, controller)

    def wrapped(batch, cfg):
        cfg["policy"].update(rl_run=os.environ["D57_RUN"], iteration=int(os.environ["D57_ITER"]), use_as="act")
        assert not cfg["control"].get("prior_only") and not (cfg.get("prior") or {}).get("student")
        done = inner(batch, cfg)

        def finish(sim):
            result = done(sim)
            result["teacher"] = dict(rl_run=os.environ["D57_RUN"], iteration=int(os.environ["D57_ITER"]),
                                     acting=sim.rl_policy is not None and sim.expert_use == "act")
            assert result["teacher"]["acting"]
            return result
        return finish
    return wrapped


base.ARMS = ARMS
base.plan = plan
base.configure = configure

if __name__ == "__main__":
    base.main()
