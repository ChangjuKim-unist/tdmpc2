"""Design 35, part B (research/docs/design35_horizon_sweep_ko.md): horizon-matched retraining.

  retrain --cell C --seed S --hm 10
        IRG's retraining step (design 28 cmd_retrain, same identified actuators, budget and schedule) with the TD-MPC2 horizon set
        to hm for both training (consistency / value targets) and planning. The seed's identification (done.json) is copied from
        the source design. At the end design 28's routine evaluates the agent on 20 shifted and 5 nominal episodes
        (environment seed 3000 + s) planning hm steps ahead.
  eval25 --cell C --seed S
        the horizon-matched agent planned 25 steps ahead, 10 shifted episodes (environment seed 3000 + s), as design 34
  summarize
The torque-limit cell imports d31 (which points design 28's routine at the torque-limit simulator), as design 32 did.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

SRC = {'quadruped-run__leg_0': '/mnt/newssd/cjkim/td/d28', 'quadruped-run__motor_0.35': '/mnt/newssd/cjkim/td/d28',
	   'quadruped-run__tlim_0.2': '/mnt/newssd/cjkim/td/d32'}
OUT = '/mnt/newssd/cjkim/td/d35m'
SEEDS = list(range(49, 57))


def patch_horizon(hm):
	import d01
	orig = d01.parse_cfg

	def pc(cfg):
		cfg.horizon = hm
		return orig(cfg)
	d01.parse_cfg = pc


def cmd_retrain(a):
	if a.cell.endswith('tlim_0.2'):
		import d31
		d31.MODE = 'E'
	patch_horizon(a.hm)
	import d28
	root = f'{a.out_root}/{a.cell}/s{a.seed:02d}'
	os.makedirs(root, exist_ok=True)
	if not os.path.exists(f'{root}/done.json'):
		shutil.copy(f'{a.src or SRC[a.cell]}/{a.cell}/s{a.seed:02d}/done.json', f'{root}/done.json')
	ns = argparse.Namespace(cell=a.cell, seed=a.seed, arm='RKF', out_root=a.out_root, steps=a.steps if a.steps else d28.STEPS,
							seed_steps=a.seed_steps or d28.SEED_STEPS, eval_freq=a.eval_freq or d28.EVAL_FREQ, curve_eps=d28.CURVE_EPS,
							eval_eps=a.eval_eps or d28.EVAL_EPS, nom_eps=a.nom_eps or d28.NOM_EPS)
	d28.cmd_retrain(ns)


def cmd_eval25(a):
	if a.cell.endswith('tlim_0.2'):
		import d31
	import torch
	import d35
	from d01 import domain_of, dump
	from d07 import fresh
	from d20 import run_set, summ
	out = f'{a.out_root}/{a.cell}/s{a.seed:02d}/eval25.json'
	if os.path.exists(out):
		print('exists, skip', out, flush=True)
		return
	task, cond, cfg, env, sh = d35.setup(a.cell)
	cfg.horizon = 25
	ag = fresh(cfg)
	ag.load(f'{a.out_root}/{a.cell}/s{a.seed:02d}/RKF/final.pt')
	eps, _ = run_set(ag, env, sh, domain_of(task), cond, 10, True, 3000 + a.seed)
	dump(out, dict(cell=a.cell, seed=a.seed, horizon=25, summary=summ(eps), episodes=d35.slim(eps)))
	print('d35r eval25', a.cell, a.seed, {k: round(v, 2) for k, v in summ(eps).items()}, flush=True)


def cmd_summarize(a):
	from d07 import interval
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	f = lambda iv: f"{iv['mean']:+.1f} [{iv['t'][0]:+.1f}, {iv['t'][1]:+.1f}]"
	L = ['# 설계 35 B 결과: 예측 길이에 맞춘 재학습 (자동 생성, `d35r.py summarize`)\n',
		 f'재학습 길이 {a.hm}. RETm = 길이 {a.hm}로 재학습한 agent, RET = 길이 3으로 재학습한 agent(설계 28, 32). 같은 길이로 계획, 바뀐 조건 20 에피소드(길이 25는 10 에피소드). 구간은 seed 단위 짝 차이의 양쪽 t 97.5 %.\n',
		 '| 조건 | 계획 길이 | seed | PRE | PLAIN | RET | RETm | RETm − RET | RETm − PRE | RETm − PLAIN | 판정 (RETm − RET) |\n|---|---|---|---|---|---|---|---|---|---|---|']
	R = {}
	for cell in SRC:
		for H, eps_dir in ((a.hm, f'{a.d35_root}/{cell}/h{a.hm}'), (25, f'{a.d34_root}/{cell}')):
			v = {}
			for s in SEEDS:
				if H == 25:
					m = ld(f'{a.out_root}/{cell}/s{s:02d}/eval25.json')
					rm = m['summary']['ret'] if m else None
				else:
					m = ld(f'{a.out_root}/{cell}/s{s:02d}/RKF/done.json')
					rm = m['shift']['summary']['ret'] if m else None
				arms = {arm: ld(f'{eps_dir}/{arm}_s{s:02d}.json') for arm in ('PRE', 'PLAIN', 'RET')}
				if rm is not None and all(x is not None for x in arms.values()):
					v[s] = dict(RETm=rm, **{k: x['summary']['ret'] for k, x in arms.items()})
			if not v:
				continue
			ss = sorted(v)
			d = lambda x, y: interval([v[s][x] - v[s][y] for s in ss])
			e = dict(n=len(ss), mean={k: float(np.mean([v[s][k] for s in ss])) for k in ('PRE', 'PLAIN', 'RET', 'RETm')},
					 RETm_RET=d('RETm', 'RET'), RETm_PRE=d('RETm', 'PRE'), RETm_PLAIN=d('RETm', 'PLAIN'))
			lo, hi = e['RETm_RET']['t']
			e['verdict'] = '높다' if lo > 0 else ('낮다' if hi < 0 else '구분 안 됨')
			R[f'{cell}_h{H}'] = e
			mm = e['mean']
			L.append(f"| {cell} | {H} | {e['n']} | {mm['PRE']:.1f} | {mm['PLAIN']:.1f} | {mm['RET']:.1f} | {mm['RETm']:.1f} | {f(e['RETm_RET'])} | {f(e['RETm_PRE'])} | {f(e['RETm_PLAIN'])} | {e['verdict']} |")
	from d01 import dump
	os.makedirs(a.res_dir, exist_ok=True)
	dump(f'{a.res_dir}/summary.json', R)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['retrain', 'eval25', 'summarize'])
	ap.add_argument('--cell', default='quadruped-run__leg_0')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--hm', type=int, default=10)
	ap.add_argument('--steps', type=int, default=0, help='smoke tests only (with another --out_root)')
	ap.add_argument('--seed_steps', type=int, default=0, help='smoke tests only')
	ap.add_argument('--eval_freq', type=int, default=0, help='smoke tests only')
	ap.add_argument('--eval_eps', type=int, default=0, help='smoke tests only')
	ap.add_argument('--nom_eps', type=int, default=0, help='smoke tests only')
	ap.add_argument('--src', default=None)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d35_root', default='/mnt/newssd/cjkim/td/d35_all')
	ap.add_argument('--d34_root', default='/mnt/newssd/cjkim/td/d34_all')
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	if a.steps or a.seed_steps or a.eval_freq or a.eval_eps or a.nom_eps:
		assert a.out_root != OUT
	{'retrain': cmd_retrain, 'eval25': cmd_eval25, 'summarize': cmd_summarize}[a.cmd](a)
