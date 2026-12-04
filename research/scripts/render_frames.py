"""Render frames of one evaluation episode for the manuscript figures (not an experiment; no numbers are taken from it).

  render_frames.py --cond leg_0 [--ckpt path/final.pt] --seed 3049 --steps 60 140 220 300 --out dir --tag name
The disabled leg (front left, actuators 0-2) is tinted orange when --tint is given."""
import argparse
import os

import numpy as np

from d01 import domain_of, phys_of, reseed_env
from d07 import fresh
from d27 import make27

ap = argparse.ArgumentParser()
ap.add_argument('--task', default='quadruped-run')
ap.add_argument('--cond', default='leg_0')
ap.add_argument('--ckpt', default='')
ap.add_argument('--seed', type=int, default=3049)
ap.add_argument('--steps', type=int, nargs='*', default=[60, 140, 220, 300])
ap.add_argument('--camera', default='')
ap.add_argument('--h', type=int, default=360)
ap.add_argument('--w', type=int, default=480)
ap.add_argument('--tint', action='store_true')
ap.add_argument('--camdist', type=float, default=1.0, help='move the camera away from its target by this factor')
ap.add_argument('--out', required=True)
ap.add_argument('--tag', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg, env, agent, sh = make27(a.task)
if a.ckpt:
	agent = fresh(cfg)
	agent.load(a.ckpt)
p = phys_of(env)
m = p.model
names = [m.camera(i).name for i in range(m.ncam)]
print('cameras', names, flush=True)
cam = a.camera if a.camera else names[0]
m.cam_pos[names.index(cam)] *= a.camdist
if a.tint:
	for g in range(m.ngeom):
		b = m.body(m.geom_bodyid[g]).name
		if 'front_left' in b:
			m.geom_rgba[g] = [0.95, 0.45, 0.19, 1.0]
			m.geom_matid[g] = -1
sh.set(a.cond)
reseed_env(env, a.seed)
obs, R = env.reset(), 0.0
for t in range(max(a.steps) + 1):
	action = agent.act(obs, t0=t == 0, eval_mode=True)
	obs, r, done, _ = env.step(action)
	R += float(r)
	if t in a.steps:
		img = p.render(height=a.h, width=a.w, camera_id=cam)
		np.save(f'{a.out}/{a.tag}_{t:04d}.npy', img)
print(a.tag, 'return up to last frame', round(R, 1), flush=True)
