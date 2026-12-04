"""Design 35 (research/docs/design35_horizon_sweep_ko.md): do the horizon-3 verdicts hold at planning horizons 5 and 10, and why
does the retrained agent lose its lead at horizon 25?

  eval  --cell C --seed S --horizon H [--arms PRE,PLAIN,RET]
        PRE (public checkpoint), PLAIN (the seed's fine-tuned latent dynamics, BASE in models.pt) and RET (the seed's retrained
        agent, RKF/final.pt), planned with cfg.horizon = H, 20 shifted episodes (environment seed 3000 + s, as designs 28 / 32)
  eval  --cell C --seed S --arms PI_PRE,PI_RET
        diagnostic: the policy prior alone (cfg.mpc = False, mean action), no planning, same 20 episodes
  kstep --cell C --seed S
        diagnostic: k-step prediction error (k = 1..25) of the PRE, PLAIN and RET models on the seed's collected data D
        (data.npz, ten episodes of the unadapted planner on the changed robot): latent error normalised by the variance of the
        model's own encoded latents, and the absolute error of the predicted k-step reward sum per step
  summarize
Agents come from design 28 (leg, motor) and design 32 (torque limit). No training. Smoke tests must pass --out_root.
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import math as tdmath
from d01 import domain_of, dump
from d07 import fresh, interval
from d20 import run_set, summ
from d27 import make27
import d31

OUT = '/mnt/newssd/cjkim/td/d35'
SRC = {'quadruped-run__leg_0': '/mnt/newssd/cjkim/td/d28', 'quadruped-run__motor_0.35': '/mnt/newssd/cjkim/td/d28',
	   'quadruped-run__tlim_0.2': '/mnt/newssd/cjkim/td/d32'}
SEEDS, EPS, HS, KMAX = list(range(49, 65)), 20, (3, 5, 10), 25
ARMS = ('PRE', 'PLAIN', 'RET')


def slim(eps):
	return [{k: v for k, v in e.items() if not isinstance(v, (list, dict))} for e in eps]


def setup(cell):
	task, cond = cell.split('__')
	if cell.endswith('tlim_0.2'):
		cfg, env, _, sh = d31.make31(task)
	else:
		cfg, env, _, sh = make27(task)
	return task, cond, cfg, env, sh


def load_arm(cfg, root, arm):
	ag = fresh(cfg)
	if arm == 'PLAIN':
		ag.model._dynamics.load_state_dict(torch.load(f'{root}/models.pt')['BASE'])
	elif arm in ('RET', 'PI_RET'):
		ag.load(f'{root}/RKF/final.pt')
	return ag


def cmd_eval(a):
	s, cell = a.seed, a.cell
	task, cond, cfg, env, sh = setup(cell)
	root = f'{a.src or SRC[cell]}/{cell}/s{s:02d}'
	domain = domain_of(task)
	for arm in a.arms.split(','):
		pi = arm.startswith('PI_')
		tag = 'pi' if pi else f'h{a.horizon}'
		os.makedirs(f'{a.out_root}/{cell}/{tag}', exist_ok=True)
		out = f'{a.out_root}/{cell}/{tag}/{arm}_s{s:02d}.json'
		if os.path.exists(out):
			print('exists, skip', out, flush=True)
			continue
		cfg.horizon = cfg_h = (3 if pi else a.horizon)                       # planning horizon only; models were trained at 3
		cfg.mpc = not pi
		ag = load_arm(cfg, root, arm)
		t0 = time.time()
		eps, _ = run_set(ag, env, sh, domain, cond, a.eps, True, 3000 + s)
		res = dict(cell=cell, seed=s, arm=arm, horizon=cfg_h, mpc=cfg.mpc, summary=summ(eps), episodes=slim(eps), seconds=time.time() - t0)
		dump(out, res)
		print('d35', cell, arm, s, tag, {k: round(v, 2) for k, v in res['summary'].items()}, f'{res["seconds"]:.0f}s', flush=True)
		cfg.mpc = True
		del ag
		torch.cuda.empty_cache()


@torch.no_grad()
def kstep_errors(ag, cfg, d, kmax=KMAX, stride=5):
	m = ag.model
	obs = torch.as_tensor(d['obs'], dtype=torch.float32, device='cuda')
	act = torch.as_tensor(d['act'], dtype=torch.float32, device='cuda')
	rew = torch.as_tensor(d['rew'], dtype=torch.float32, device='cuda')
	E, T = act.shape[:2]
	zs = m.encode(obs.reshape(E * (T + 1), -1), None).reshape(E, T + 1, -1)
	var = zs.reshape(-1, zs.shape[-1]).var(0).mean()
	starts = torch.arange(0, T - kmax + 1, stride, device='cuda')
	z = zs[:, starts].reshape(-1, zs.shape[-1])
	pr = torch.zeros(z.shape[0], device='cuda')
	tr = torch.zeros(z.shape[0], device='cuda')
	lat, rwd = [], []
	for k in range(kmax):
		a_k = act[:, starts + k].reshape(-1, act.shape[-1])
		pr = pr + tdmath.two_hot_inv(m.reward(z, a_k, None), cfg).squeeze(-1)
		tr = tr + rew[:, starts + k].reshape(-1)
		z = m.next(z, a_k, None)
		tgt = zs[:, starts + k + 1].reshape(-1, zs.shape[-1])
		lat.append(float(((z - tgt) ** 2).mean(-1).mean() / var))
		rwd.append(float((pr - tr).abs().mean() / (k + 1)))
	return dict(latent=lat, reward=rwd)


def cmd_kstep(a):
	s, cell = a.seed, a.cell
	task, cond, cfg, env, sh = setup(cell)
	root = f'{a.src or SRC[cell]}/{cell}/s{s:02d}'
	os.makedirs(f'{a.out_root}/{cell}/kstep', exist_ok=True)
	out = f'{a.out_root}/{cell}/kstep/s{s:02d}.json'
	if os.path.exists(out):
		print('exists, skip', out, flush=True)
		return
	d = np.load(f'{root}/data.npz')
	d = {k: d[k] for k in ('obs', 'act', 'rew')}
	res = dict(cell=cell, seed=s)
	for arm in ARMS:
		ag = load_arm(cfg, root, arm)
		res[arm] = kstep_errors(ag, cfg, d)
		del ag
		torch.cuda.empty_cache()
	dump(out, res)
	print('d35 kstep', cell, s, {arm: [round(res[arm]['reward'][k], 3) for k in (0, 2, 9, 24)] for arm in ARMS}, flush=True)


def verdict(iv, hi_word, lo_word):
	lo, hi = iv['t']
	return hi_word if lo > 0 else (lo_word if hi < 0 else '구분 안 됨')


def cmd_summarize(a):
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	f = lambda iv: f"{iv['mean']:+.1f} [{iv['t'][0]:+.1f}, {iv['t'][1]:+.1f}]"
	L = ['# 설계 35 결과 (자동 생성, `d35.py summarize`)\n',
		 '바뀐 조건 20 에피소드(환경 seed 3000 + s). 구간은 seed 단위 짝 차이의 양쪽 t 97.5 %다. 길이 25는 설계 34(10 에피소드)의 값을 보고만 한다.\n']
	R = {}
	for cell in SRC:
		R[cell] = {}
		for H in HS:
			v = {arm: {s: ld(f'{a.out_root}/{cell}/h{H}/{arm}_s{s:02d}.json') for s in SEEDS} for arm in ARMS}
			common = [s for s in SEEDS if all(v[arm][s] is not None for arm in ARMS)]
			if not common:
				continue
			m = lambda arm, k='ret': [v[arm][s]['summary'][k] for s in common]
			d = lambda x, y: interval((np.asarray(m(x)) - np.asarray(m(y))).tolist())
			e = dict(n=len(common), mean={arm: float(np.mean(m(arm))) for arm in ARMS},
					 falls={arm: float(np.mean(m(arm, 'falls'))) for arm in ARMS}, fallen={arm: float(np.mean(m(arm, 'fallen_frac'))) for arm in ARMS},
					 PLAIN_PRE=d('PLAIN', 'PRE'), RET_PRE=d('RET', 'PRE'), RET_PLAIN=d('RET', 'PLAIN'))
			e['H1'] = verdict(e['PLAIN_PRE'], '돕는다', '해롭다')
			e['H2_PRE'] = verdict(e['RET_PRE'], '높다', '낮다')
			e['H2_PLAIN'] = verdict(e['RET_PLAIN'], '높다', '낮다')
			R[cell][f'h{H}'] = e
		pv = {arm: {s: ld(f'{a.out_root}/{cell}/pi/{arm}_s{s:02d}.json') for s in SEEDS} for arm in ('PI_PRE', 'PI_RET')}
		pc = [s for s in SEEDS if all(pv[arm][s] is not None for arm in pv)]
		if pc:
			R[cell]['pi'] = dict(n=len(pc), mean={arm: float(np.mean([pv[arm][s]['summary']['ret'] for s in pc])) for arm in pv},
								 PIRET_PIPRE=interval([pv['PI_RET'][s]['summary']['ret'] - pv['PI_PRE'][s]['summary']['ret'] for s in pc]))
		ks = [ld(f'{a.out_root}/{cell}/kstep/s{s:02d}.json') for s in SEEDS]
		ks = [k for k in ks if k is not None]
		if ks:
			R[cell]['kstep'] = {arm: {q: np.mean([k[arm][q] for k in ks], 0).tolist() for q in ('latent', 'reward')} for arm in ARMS}
			R[cell]['kstep']['n'] = len(ks)
	d34 = ld(a.d34_json) or {}
	L.append('| 조건 | 길이 | seed | PRE | PLAIN | RET | PLAIN − PRE | RET − PRE | RET − PLAIN | H1 | H2 (PRE) | H2 (PLAIN) |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
	for cell, r in R.items():
		for H in HS:
			e = r.get(f'h{H}')
			if e:
				L.append(f"| {cell} | {H} | {e['n']} | {e['mean']['PRE']:.1f} | {e['mean']['PLAIN']:.1f} | {e['mean']['RET']:.1f} | {f(e['PLAIN_PRE'])} | {f(e['RET_PRE'])} | {f(e['RET_PLAIN'])} | {e['H1']} | {e['H2_PRE']} | {e['H2_PLAIN']} |")
		e = d34.get(cell)
		if e:
			L.append(f"| {cell} | 25 (설계 34, 10 에피소드) | {e['n']} | {e['mean']['PRE']:.1f} | {e['mean']['PLAIN']:.1f} | {e['mean']['RET']:.1f} | {f(e['PLAIN_PRE'])} | {f(e['RET_PRE'])} | {f(e['RET_PLAIN'])} | | | |")
	L.append('\n진단 (판정 없음): 넘어짐 횟수 / 넘어져 있는 시간 비율\n')
	L.append('| 조건 | 길이 | PRE | PLAIN | RET |\n|---|---|---|---|---|')
	for cell, r in R.items():
		for H in HS:
			e = r.get(f'h{H}')
			if e:
				g = lambda arm: f"{e['falls'][arm]:.2f} / {e['fallen'][arm]:.2f}"
				L.append(f"| {cell} | {H} | {g('PRE')} | {g('PLAIN')} | {g('RET')} |")
	L.append('\n진단 (판정 없음): planning 없이 정책 prior만 쓴 return\n')
	L.append('| 조건 | seed | PI_PRE | PI_RET | PI_RET − PI_PRE |\n|---|---|---|---|---|')
	for cell, r in R.items():
		e = r.get('pi')
		if e:
			L.append(f"| {cell} | {e['n']} | {e['mean']['PI_PRE']:.1f} | {e['mean']['PI_RET']:.1f} | {f(e['PIRET_PIPRE'])} |")
	L.append('\n진단 (판정 없음): k스텝 예측 오차, seed 평균 (latent는 자기 latent 분산으로 나눈 값, reward는 스텝당 |예측 합 − 실제 합|)\n')
	L.append('| 조건 | 모델 | latent k=1 / 3 / 10 / 25 | reward k=1 / 3 / 10 / 25 |\n|---|---|---|---|')
	for cell, r in R.items():
		e = r.get('kstep')
		if e:
			for arm in ARMS:
				q = lambda key: ' / '.join(f'{e[arm][key][k]:.3f}' for k in (0, 2, 9, 24))
				L.append(f"| {cell} | {arm} | {q('latent')} | {q('reward')} |")
	os.makedirs(a.res_dir, exist_ok=True)
	dump(f'{a.res_dir}/summary.json', R)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['eval', 'kstep', 'summarize'])
	ap.add_argument('--cell', default='quadruped-run__leg_0')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--arms', default=','.join(ARMS))
	ap.add_argument('--eps', type=int, default=EPS)
	ap.add_argument('--horizon', type=int, default=5)
	ap.add_argument('--src', default=None)
	ap.add_argument('--d34_json', default='research/results/d34/summary.json')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	{'eval': cmd_eval, 'kstep': cmd_kstep, 'summarize': cmd_summarize}[a.cmd](a)
