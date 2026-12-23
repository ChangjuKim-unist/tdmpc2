"""Design 118: the design-105/107 teacher pipeline (d105_expert.py: leg mixture, design-62 hold, nuisance DR, PPO) continued from a
design-107 per-leg teacher (D118_LOAD="RUN CHECKPOINT", d45_expert.py option) with a share of the resets started from student
leg-paralysis walking states (d118_reset.py, attached right after the mixture). Export as before."""
import argparse
import sys
from pathlib import Path

from simdist.utils import paths

import d105_expert
import d105_mix
import d118_reset
import d37_expert


def train():
    original = d105_mix.attach

    def attach(env):
        original(env)
        d118_reset.attach(env)

    d105_mix.attach = attach
    d105_expert.train()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "export"])
    p.add_argument("--run")
    args = p.parse_args()
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    if args.stage == "train":
        train()
    else:
        d37_expert.export(args.run)
