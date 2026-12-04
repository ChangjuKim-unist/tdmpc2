"""Design 33 (research/docs/design33_fill_missing_arms_ko.md): the arms missing from the manuscript's Fig. 3.

  teval --arm PLAIN|PEN1 --seed S   torque limit x0.2 (design 32): the planner with design 32's fine-tuned latent dynamics
                                    (BASE in models.pt) alone (PLAIN), or with design 10's uncertainty penalty lambda = 1 (PEN1);
                                    20 shifted episodes (seed 3000 + s, as design 32) and 5 nominal ones
  wk1   --seed S                    walker-run, one-step delay: design 29's K1 control for the walker, i.e. retraining in the
                                    nominal simulator (pretrained start, 5,000 seed steps, 100,000 steps, no real data, final
                                    checkpoint), evaluated alone under the delay (20 episodes, seed 3000 + s, as design 25) and nominal (5)
  summarize                         report table (no verdicts): means and shares of the lost return, paired with designs 25 / 32
Randomized continued training under the torque limit is design 31's existing `xeval --src DR` (design 30's agents).
Smoke tests must pass --out_root (another folder) and may shorten with --steps / --seed_steps / --eval_eps / --nom_eps.
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common.buffer import Buffer

from d01 import domain_of, dump, reseed_env, run_episode, summary
from d02 import pen_value
from d07 import fresh, interval
from d13 import to_td
from d16 import make16
from d20 import run_set, summ
import d31

OUT, D32, D25 = '/mnt/newssd/cjkim/td/d33', '/mnt/newssd/cjkim/td/d32', '/mnt/newssd/cjkim/td/d25'
TCELL, WTASK, WCOND = 'quadruped-run__tlim_0.2', 'walker-run', 'delay_1'
TSEEDS, WSEEDS = list(range(49, 65)), list(range(33, 49))
EVAL_EPS, NOM_EPS, STEPS, SEED_STEPS, EVAL_FREQ, CURVE_EPS = 20, 5, 100_000, 5_000, 20_000, 5


def slim(eps):
	return [{k: v for k, v in e.items() if not isinstance(v, (list, dict))} for e in eps]


def cmd_teval(a):
	s = a.seed
	out = f'{a.out_root}/teval/{a.arm}_s{s:02d}.json'
	src = f'{a.d32_root}/{TCELL}/s{s:02d}/models.pt'
	if os.path.exists(out) or not os.path.exists(src):
		print('exists or no fine-tuned model, skip', out, src, flush=True)
		return
	cfg, env, agent0, sh = d31.make31(d31.TASK)
	domain, cond = domain_of(d31.TASK), TCELL.split('__')[1]
	ag = fresh(cfg)
	ag.model._dynamics.load_state_dict(torch.load(src)['BASE'])
	if a.arm == 'PEN1':
		ag._estimate_value = pen_value(ag, 1.0)                              # design 10's PEN1
	res = dict(arm=a.arm, seed=s, src=src)
	for c, n, real in (('shift', a.eval_eps, cond), ('nominal', a.nom_eps, 'nominal')):
		t0 = time.time()
		eps, _ = run_set(ag, env, sh, domain, real, n, True, 3000 + s)
		res[c] = dict(summary=summ(eps), episodes=slim(eps), seconds=time.time() - t0)
		print('teval', a.arm, s, c, {k: round(v, 2) for k, v in res[c]['summary'].items()}, flush=True)
	os.makedirs(os.path.dirname(out), exist_ok=True)
	dump(out, res)


def cmd_wk1(a):
	s = a.seed
	folder = f'{a.out_root}/wk1/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	cfg, env, agent, sh = make16(WTASK, compile_=True, seed=s)
	cfg.steps = a.steps + a.seed_steps
	cfg.buffer_size = cfg.steps + 1000
	buffer, domain = Buffer(cfg), domain_of(WTASK)
	log = dict(seed=s, args=vars(a), evals=[], train=[])
	step, t0, last = 0, time.time(), {}

	def evaluate():                                                          # record only, under the delay
		reseed_env(env, 4000 + len(log['evals']))
		sh.set(WCOND)
		row = dict(step=step, seconds=time.time() - t0, ret=summary([run_episode(agent, env, domain, True)[0] for _ in range(a.curve_eps)]))
		sh.set('nominal')
		log['evals'].append(row)
		dump(f'{folder}/log.json', log)
		print('wk1', s, 'eval (delay)', step, round(row['ret']['ret'], 1), flush=True)

	sh.set('nominal')
	while step <= cfg.steps:
		if step % a.eval_freq == 0:
			evaluate()
		obs, done, R = env.reset(), False, 0.0
		tds = [to_td(env, obs)]
		while not done:
			action = agent.act(obs, t0=len(tds) == 1, eval_mode=False)
			obs, reward, done, _ = env.step(action)
			tds.append(to_td(env, obs, action, reward))
			R += float(reward)
			if step >= a.seed_steps and buffer.num_eps > 0:
				last = agent.update(buffer)
			step += 1
		buffer.add(torch.cat(tds))
		log['train'].append(dict(step=step, ret=R, **{k_: float(v) for k_, v in last.items()}))
	agent.save(f'{folder}/final.pt')
	dump(f'{folder}/log.json', log)
	out = dict(seed=s, train_seconds=time.time() - t0, curve=log['evals'])
	for c, n, real in (('shift', a.eval_eps, WCOND), ('nominal', a.nom_eps, 'nominal')):
		eps, _ = run_set(agent, env, sh, domain, real, n, True, 3000 + s)     # same environment seeds as design 25
		out[c] = dict(summary=summ(eps), episodes=slim(eps))
		print('wk1', s, c, {k: round(v, 2) for k, v in out[c]['summary'].items()}, flush=True)
	out['seconds'] = time.time() - t0
	dump(f'{folder}/done.json', out)


def cmd_summarize(a):
	"""Report only (no verdicts): arm means, the paired difference to the unadapted planner of designs 32 / 25, and the share of
	the lost return (difference / (nominal return - unadapted return)), as in the manuscript's Fig. 3."""
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	L, R = ['# 설계 33 결과 (자동 생성, `d33.py summarize`, 판정 없음)\n', '구간은 seed 단위 짝 차이의 양쪽 t 구간 97.5 %다.\n'], {}
	pre = {s: ld(f'{a.d32_root}/{TCELL}/s{s:02d}/done.json') for s in TSEEDS}
	arms = {'PLAIN': lambda s: ld(f'{a.out_root}/teval/PLAIN_s{s:02d}.json'), 'PEN1': lambda s: ld(f'{a.out_root}/teval/PEN1_s{s:02d}.json'),
			'DR': lambda s: ld(f'{a.out_root}/xeval/{TCELL}/DR_s{s:02d}.json')}
	for name, f in arms.items():
		x, z = [], []
		for s in TSEEDS:
			r, p = f(s), pre[s]
			if r is None or p is None:
				continue
			v = r['shift']['summary']['ret'] if 'shift' in r else r['summary']['ret']
			x.append(v)
			z.append(p['PRE']['shift']['summary']['ret'])
		if not x:
			continue
		d = np.asarray(x) - np.asarray(z)
		R[f'tor_{name}'] = dict(n=len(x), mean=float(np.mean(x)), diff=interval(d.tolist()), pre=float(np.mean(z)))
	wp = {s: ld(f'{a.d25_root}/{WTASK}__{WCOND}/s{s:02d}/done.json') for s in WSEEDS}
	x, z = [], []
	for s in WSEEDS:
		r, p = ld(f'{a.out_root}/wk1/s{s:02d}/done.json'), wp[s]
		if r is None or p is None:
			continue
		x.append(r['shift']['summary']['ret'])
		z.append(p['PRE']['shift']['summary']['ret'])
	if x:
		d = np.asarray(x) - np.asarray(z)
		R['del_K1'] = dict(n=len(x), mean=float(np.mean(x)), diff=interval(d.tolist()), pre=float(np.mean(z)))
	L.append('| 팔 | seed 수 | 평균 return | 적응 없음 평균 | 차이 [97.5 %] |\n|---|---|---|---|---|')
	for k, v in R.items():
		L.append(f"| {k} | {v['n']} | {v['mean']:.1f} | {v['pre']:.1f} | {v['diff']['mean']:+.1f} [{v['diff']['t'][0]:+.1f}, {v['diff']['t'][1]:+.1f}] |")
	os.makedirs(a.res_dir, exist_ok=True)
	dump(f'{a.res_dir}/summary.json', R)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['teval', 'wk1', 'summarize'])
	ap.add_argument('--arm', choices=['PLAIN', 'PEN1'], default='PLAIN')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--steps', type=int, default=STEPS)
	ap.add_argument('--seed_steps', type=int, default=SEED_STEPS)
	ap.add_argument('--eval_freq', type=int, default=EVAL_FREQ)
	ap.add_argument('--curve_eps', type=int, default=CURVE_EPS)
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS)
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d32_root', default=D32)
	ap.add_argument('--d25_root', default=D25)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	{'teval': cmd_teval, 'wk1': cmd_wk1, 'summarize': cmd_summarize}[a.cmd](a)
