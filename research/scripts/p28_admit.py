"""Unregistered offline diagnostic for design 28 (development seeds 1-8, existing data only; used to fix the admission threshold
before the confirmatory seeds are measured). For each (cell, seed): fit the per-actuator k of design 26's transform on 8 of the 10
real episodes and report, on the 2 held-out episodes, the 3-step latent error of the frozen pretrained model in T_k-rewritten
coordinates divided by its error in raw coordinates. 'nominal' uses 10 nominal-simulation episodes as if they were the real data.

  GPU=0 research/scripts/td.sh research/scripts/p28_admit.py --cell quadruped-run__friction_0.15
"""
import argparse
import copy
import json

import numpy as np
import torch

from d01 import cell_parts, dump
from d02 import load_sim
from d16 import make16
from d21 import window_error
from d26 import FIT_STEPS, fit_k, quad_layout, str_window_error

SRC = {'quadruped-run__leg_0': '/mnt/newssd/cjkim/td/d21', 'quadruped-run__motor_0.35': '/mnt/newssd/cjkim/td/d21',
	   'quadruped-run__friction_0.15': '/mnt/newssd/cjkim/td/d10'}

if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--cell', required=True)
	ap.add_argument('--out', default='/mnt/newssd/cjkim/td/p28')
	a = ap.parse_args()
	task = 'quadruped-run' if a.cell == 'nominal' else cell_parts(a.cell)[0]
	cfg, env, agent0, sh = make16(task)
	lay = quad_layout(env)
	for p in agent0.model.parameters():
		p.requires_grad_(False)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	tau = 0.1
	out = {}
	for s in range(1, 9):
		if a.cell == 'nominal':
			sim = load_sim(task)
			idx = np.random.RandomState(s).permutation(sim['obs'].shape[0])[:10]
			data = {k: sim[k][idx] for k in ('obs', 'act', 'rew')}
		else:
			d = np.load(f'{SRC[a.cell]}/{a.cell}/s{s:02d}/data.npz')
			data = {k: d[k] for k in ('obs', 'act', 'rew')}
		E = data['obs'].shape[0]
		held = [E // 2 - 1, E - 1]
		train = [e for e in range(E) if e not in held]
		tf, _ = fit_k(cfg, agent0.model, dyn0, lay, tau, {k: v[train] for k, v in data.items()}, s, FIT_STEPS)
		r = {}
		for name, eps in (('held', held), ('train', train)):
			es = str_window_error(agent0.model, dyn0, tf, cfg, data['obs'][eps], data['act'][eps])['all']
			en = window_error(agent0.model, dyn0, None, cfg, data['obs'][eps], data['act'][eps])['all']
			r[name] = dict(str=es, nom=en, ratio=es / en)
		r['k'] = [float(v) for v in tf.kk()]
		out[s] = r
		print(a.cell, s, 'held ratio', round(r['held']['ratio'], 3), 'train ratio', round(r['train']['ratio'], 3), 'nom err', round(r['held']['nom'], 5),
			  'k', [round(v, 2) for v in r['k']], flush=True)
	print(a.cell, 'held ratio min / mean / max', [round(float(f([v['held']['ratio'] for v in out.values()])), 3) for f in (np.min, np.mean, np.max)], flush=True)
	dump(f'{a.out}/{a.cell}.json', out)
