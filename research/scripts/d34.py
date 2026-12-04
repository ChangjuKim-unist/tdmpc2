"""Design 34 (research/docs/design34_horizon25_ko.md): existing agents evaluated with planning horizon 25.

  eval --cell quadruped-run__leg_0|quadruped-run__motor_0.35|quadruped-run__tlim_0.2 --seed S
        PRE (public checkpoint), PLAIN (the seed's fine-tuned latent dynamics, BASE in models.pt) and RET (the seed's retrained
        agent, RKF/final.pt), each with cfg.horizon = 25, 10 shifted episodes (environment seed 3000 + s, as designs 28 / 32)
  summarize   report table: paired differences per condition (two-sided 97.5 % t intervals over seeds) and the verdicts of
              the design (H1: PLAIN - PRE; H2: RET - PRE, RET - PLAIN); horizon-3 values of the same episodes (report only)
Agents come from design 28 (leg, motor) and design 32 (torque limit). No training. Smoke tests must pass --out_root.
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from d01 import domain_of, dump
from d07 import fresh, interval
from d20 import run_set, summ
from d27 import make27
import d31

OUT = '/mnt/newssd/cjkim/td/d34'
SRC = {'quadruped-run__leg_0': '/mnt/newssd/cjkim/td/d28', 'quadruped-run__motor_0.35': '/mnt/newssd/cjkim/td/d28',
	   'quadruped-run__tlim_0.2': '/mnt/newssd/cjkim/td/d32'}
D33 = '/mnt/newssd/cjkim/td/d33_all'
SEEDS, EPS, H = list(range(49, 65)), 10, 25
ARMS = ('PRE', 'PLAIN', 'RET')


def slim(eps):
	return [{k: v for k, v in e.items() if not isinstance(v, (list, dict))} for e in eps]


def cmd_eval(a):
	s, cell = a.seed, a.cell
	task, cond = cell.split('__')
	root = f'{a.src or SRC[cell]}/{cell}/s{s:02d}'
	os.makedirs(f'{a.out_root}/{cell}', exist_ok=True)
	if cell.endswith('tlim_0.2'):
		cfg, env, _, sh = d31.make31(task)
	else:
		cfg, env, _, sh = make27(task)
	cfg.horizon = a.horizon                                                 # planning horizon only; models were trained at 3
	domain = domain_of(task)
	for arm in a.arms.split(','):
		out = f'{a.out_root}/{cell}/{arm}_s{s:02d}.json'
		if os.path.exists(out):
			print('exists, skip', out, flush=True)
			continue
		ag = fresh(cfg)
		if arm == 'PLAIN':
			ag.model._dynamics.load_state_dict(torch.load(f'{root}/models.pt')['BASE'])
		elif arm == 'RET':
			ag.load(f'{root}/RKF/final.pt')
		t0 = time.time()
		eps, _ = run_set(ag, env, sh, domain, cond, a.eps, True, 3000 + s)
		res = dict(cell=cell, seed=s, arm=arm, horizon=a.horizon, summary=summ(eps), episodes=slim(eps), seconds=time.time() - t0)
		dump(out, res)
		print('d34', cell, arm, s, f'h{a.horizon}', {k: round(v, 2) for k, v in res['summary'].items()}, f'{res["seconds"]:.0f}s', flush=True)
		del ag
		torch.cuda.empty_cache()


def verdict(iv, hi_word, lo_word):
	lo, hi = iv['t']
	return hi_word if lo > 0 else (lo_word if hi < 0 else '구분 안 됨')


def cmd_summarize(a):
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	L = ['# 설계 34 결과 (자동 생성, `d34.py summarize`)\n', '예측 길이 25, 바뀐 조건 10 에피소드(환경 seed 3000 + s). 구간은 seed 단위 짝 차이의 양쪽 t 97.5 %다.\n']
	R = {}
	for cell in SRC:
		v = {arm: {} for arm in ARMS}
		for s in SEEDS:
			for arm in ARMS:
				r = ld(f'{a.out_root}/{cell}/{arm}_s{s:02d}.json')
				if r is not None:
					v[arm][s] = r
		common = [s for s in SEEDS if all(s in v[arm] for arm in ARMS)]
		if not common:
			continue
		m = lambda arm, k='ret': [v[arm][s]['summary'][k] for s in common]
		d = lambda x, y: interval((np.asarray(m(x)) - np.asarray(m(y))).tolist())
		e = dict(n=len(common), mean={arm: float(np.mean(m(arm))) for arm in ARMS},
				 falls={arm: float(np.mean(m(arm, 'falls'))) for arm in ARMS}, fallen={arm: float(np.mean(m(arm, 'fallen_frac'))) for arm in ARMS},
				 PLAIN_PRE=d('PLAIN', 'PRE'), RET_PRE=d('RET', 'PRE'), RET_PLAIN=d('RET', 'PLAIN'))
		e['H1'] = verdict(e['PLAIN_PRE'], '길이 25에서는 돕는다', '길이 25에서도 해롭다')
		e['H2_PRE'] = verdict(e['RET_PRE'], '높다', '낮다')
		e['H2_PLAIN'] = verdict(e['RET_PLAIN'], '높다', '낮다')
		h3 = {}                                                              # report only: horizon 3, same first 10 episodes
		root = f'{a.src_root or SRC[cell]}/{cell}'
		pre3 = [ld(f'{root}/s{s:02d}/done.json') for s in common]
		ret3 = [ld(f'{root}/s{s:02d}/RKF/done.json') for s in common]
		f10 = lambda eps: float(np.mean([x['ret'] for x in eps[:EPS]]))
		if all(p is not None and 'episodes' in p['PRE']['shift'] for p in pre3):
			h3['PRE'] = float(np.mean([f10(p['PRE']['shift']['episodes']) for p in pre3]))
		if all(r is not None for r in ret3):
			h3['RET'] = float(np.mean([f10(r['shift']['episodes']) for r in ret3]))
		if cell.endswith('tlim_0.2'):
			pl = [ld(f'{a.d33_root}/teval/PLAIN_s{s:02d}.json') for s in common]
			if all(p is not None for p in pl):
				h3['PLAIN'] = float(np.mean([f10(p['shift']['episodes']) for p in pl]))
		e['h3_same_eps'] = h3
		R[cell] = e
	L.append('| 조건 | seed | PRE | PLAIN | RET | PLAIN − PRE | RET − PRE | RET − PLAIN | H1 | H2 (PRE) | H2 (PLAIN) |\n|---|---|---|---|---|---|---|---|---|---|---|')
	f = lambda iv: f"{iv['mean']:+.1f} [{iv['t'][0]:+.1f}, {iv['t'][1]:+.1f}]"
	for cell, e in R.items():
		L.append(f"| {cell} | {e['n']} | {e['mean']['PRE']:.1f} | {e['mean']['PLAIN']:.1f} | {e['mean']['RET']:.1f} | {f(e['PLAIN_PRE'])} | {f(e['RET_PRE'])} | {f(e['RET_PLAIN'])} | {e['H1']} | {e['H2_PRE']} | {e['H2_PLAIN']} |")
	L.append('\n보고 (판정 없음): 넘어짐 횟수 / 넘어져 있는 시간 비율, 그리고 같은 앞 10 에피소드의 길이 3 return\n')
	L.append('| 조건 | PRE | PLAIN | RET | 길이 3 return (같은 에피소드) |\n|---|---|---|---|---|')
	for cell, e in R.items():
		g = lambda arm: f"{e['falls'][arm]:.2f} / {e['fallen'][arm]:.2f}"
		L.append(f"| {cell} | {g('PRE')} | {g('PLAIN')} | {g('RET')} | {', '.join(f'{k} {v:.1f}' for k, v in e['h3_same_eps'].items())} |")
	os.makedirs(a.res_dir, exist_ok=True)
	dump(f'{a.res_dir}/summary.json', R)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['eval', 'summarize'])
	ap.add_argument('--cell', default='quadruped-run__leg_0')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--arms', default=','.join(ARMS))
	ap.add_argument('--eps', type=int, default=EPS)
	ap.add_argument('--horizon', type=int, default=H)
	ap.add_argument('--src', default=None)
	ap.add_argument('--src_root', default=None)
	ap.add_argument('--d33_root', default=D33)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	{'eval': cmd_eval, 'summarize': cmd_summarize}[a.cmd](a)
