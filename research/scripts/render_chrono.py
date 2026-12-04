"""Chronophotography frames for the manuscript teaser (not an experiment; no numbers are taken from it).

  run:    render_chrono.py run --cond leg_0 [--ckpt path] --seed 3049 --T 400 --out dir --tag name
          plays one evaluation episode with the planner and saves the physics state of every step (states.npz)
  render: render_chrono.py render --out dir --tag name --steps 0 20 40 --lookat x y z --dist d --az a --el e [--tint]
          replays the saved states and renders them from one fixed free camera (frames .npy)"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['run', 'render'])
ap.add_argument('--task', default='quadruped-run')
ap.add_argument('--cond', default='leg_0')
ap.add_argument('--ckpt', default='')
ap.add_argument('--seed', type=int, default=3049)
ap.add_argument('--T', type=int, default=400)
ap.add_argument('--steps', type=int, nargs='*', default=[])
ap.add_argument('--lookat', type=float, nargs=3, default=[0, 0, 0.3])
ap.add_argument('--dist', type=float, default=4.0)
ap.add_argument('--az', type=float, default=90.0)
ap.add_argument('--el', type=float, default=-20.0)
ap.add_argument('--h', type=int, default=480)
ap.add_argument('--w', type=int, default=960)
ap.add_argument('--tint', action='store_true')
ap.add_argument('--fovy', type=float, default=0, help='free-camera vertical field of view (deg); 0 keeps the model default')
ap.add_argument('--track', action='store_true', help='look at the torso of each rendered step instead of --lookat')
ap.add_argument('--bg', action='store_true', help='also render the scene without the robot (for compositing)')
ap.add_argument('--out', required=True)
ap.add_argument('--tag', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from d01 import phys_of, reseed_env
from d07 import fresh
from d27 import make27

cfg, env, agent, sh = make27(a.task)
p = phys_of(env)
m = p.model
sh.set(a.cond)
if a.mode == 'run':
	if a.ckpt:
		agent = fresh(cfg)
		agent.load(a.ckpt)
	reseed_env(env, a.seed)
	obs, R, S, X = env.reset(), 0.0, [], []
	for t in range(a.T):
		S.append(p.get_state().copy())
		X.append(p.named.data.xpos['torso'].copy())
		action = agent.act(obs, t0=t == 0, eval_mode=True)
		obs, r, done, _ = env.step(action)
		R += float(r)
	np.savez(f'{a.out}/{a.tag}_states.npz', S=np.array(S), X=np.array(X))
	print(a.tag, 'return', round(R, 1), 'torso start', X[0].round(2), 'end', X[-1].round(2), flush=True)
else:
	from dm_control.mujoco.engine import MovableCamera
	if a.tint:
		for g in range(m.ngeom):
			if m.geom(g).name != 'floor' and m.geom_group[g] < 3:
				m.geom_rgba[g] = [0.78, 0.79, 0.82, 1.0]
				m.geom_matid[g] = -1
			if 'front_left' in m.body(m.geom_bodyid[g]).name:
				m.geom_rgba[g] = [0.95, 0.45, 0.19, 1.0]
				m.geom_matid[g] = -1
	if a.fovy:
		m.vis.global_.fovy = a.fovy
	m.vis.global_.offwidth, m.vis.global_.offheight = max(a.w, 640), max(a.h, 480)
	D = np.load(f'{a.out}/{a.tag}_states.npz')
	S, X = D['S'], D['X']
	cam = MovableCamera(p, height=a.h, width=a.w)
	cam.set_pose(np.array(a.lookat), a.dist, a.az, a.el)
	for t in a.steps:
		with p.reset_context():
			p.set_state(S[t])
		if a.track:
			cam.set_pose(X[t] * np.array([1, 1, 0]) + np.array([0, 0, a.lookat[2]]), a.dist, a.az, a.el)
		np.save(f'{a.out}/{a.tag}_c{t:04d}.npy', cam.render())
	if a.bg:
		rgba = m.geom_rgba.copy()
		for g in range(m.ngeom):
			if m.geom(g).name != 'floor':
				m.geom_rgba[g, 3] = 0
		np.save(f'{a.out}/{a.tag}_bg.npy', cam.render())
		m.geom_rgba[:] = rgba
	print('rendered', len(a.steps), flush=True)
