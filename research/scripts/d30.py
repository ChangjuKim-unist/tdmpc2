"""Design 30 (research/docs/design30_domain_randomization_ko.md): a domain-randomization baseline for the two stiffness conditions.

Design 28 / 29's retraining (pretrained start, 5,000 seed steps without updates, then one update per step, no real data) with the
simulator's per-actuator stiffness k redrawn at every episode reset: with probability 1/2 one global scale g ~ U[0.2, 1] on all
actuators, otherwise one uniformly chosen leg scaled by U[0, 1] and the rest at 1 (both test conditions lie in the support).
One agent per seed, evaluated alone at two budgets of the same run: after 100,000 steps (the budget of the identified retraining,
arm DR100) and after 200,000 steps (arm DR200); each time 20 episodes in both shifted conditions and 5 in the nominal one.

  retrain   --seed S     one randomized agent + its evaluations at both budgets
  summarize              registered verdicts E1 / E2 and the report tables (needs design 29's ref28_*.json)
Smoke tests must pass --out_root (another folder) and may shorten with --marks / --seed_steps / --eval_freq / --eval_eps / ...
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
from d07 import interval
from d13 import to_td
from d20 import run_set, summ
from d26 import NU
from d27 import QUAL, epm, fmt, kvec, make27

OUT, D29 = '/mnt/newssd/cjkim/td/d30', '/mnt/newssd/cjkim/td/d29_all'
TASK = 'quadruped-run'
CONDS = ['leg_0', 'motor_0.35']
SHORT = {'leg_0': 'quadruped 다리 하나 끊김', 'motor_0.35': 'quadruped 모터 0.35배'}
SEEDS = list(range(49, 65))
MARKS = [100_000, 200_000]
ARMS = ['DR100', 'DR200']
LEGS = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]                         # yaw, lift, extend of each leg (quadruped.xml order)
G_LO, G_HI, L_LO, L_HI, K_SEED = 0.2, 1.0, 0.0, 1.0, 30000
SEED_STEPS, EVAL_FREQ, CURVE_EPS = 5_000, 20_000, 5
EVAL_EPS, NOM_EPS = 20, 5
MARGIN, V0 = 25.0, 0.9
KEYS = ('ret',) + tuple(QUAL)
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응 + 합의)', 'M': '방법 (게이트)', 'RKF': '식별 재학습 (단독)',
		'K1': 'k = 1 대조 (단독)', 'RND': '무작위 k 대조 (단독)', 'DR100': '무작위화, 같은 예산 10만 스텝 (단독)', 'DR200': '무작위화, 두 배 예산 20만 스텝 (단독)'}


def draw_k(rng):
	k = np.ones(NU)
	if rng.rand() < 0.5:
		k[:] = rng.uniform(G_LO, G_HI)
	else:
		k[LEGS[rng.randint(4)]] = rng.uniform(L_LO, L_HI)
	return k


slim = lambda eps: [{k: float(e[k]) for k in KEYS} for e in eps]


def cmd_retrain(a):
	s = a.seed
	folder = f'{a.out_root}/DR/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	rng = np.random.RandomState(K_SEED + s)
	marks = sorted(a.marks)
	cfg, env, agent, sh = make27(TASK, compile_=True, seed=s)                # as d28.cmd_retrain
	cfg.steps = marks[-1] + a.seed_steps
	cfg.buffer_size = cfg.steps + 1000
	buffer, domain = Buffer(cfg), domain_of(TASK)
	log = dict(seed=s, args=vars(a), evals=[], train=[])
	out = dict(seed=s, marks={})
	step, t0, last = 0, time.time(), {}

	def evaluate():                                                          # record only: in both real conditions
		row = dict(step=step, seconds=time.time() - t0)
		for cond in CONDS:
			reseed_env(env, 4000 + len(log['evals']))
			sh.set(cond)
			row[cond] = summary([run_episode(agent, env, domain, True)[0] for _ in range(a.curve_eps)])
		log['evals'].append(row)
		dump(f'{folder}/log.json', log)
		print('DR', s, 'eval (real)', step, {c: round(row[c]['ret'], 1) for c in CONDS}, flush=True)

	def final(mark):                                                         # the evaluation of designs 28 / 29 at this budget
		agent.save(f'{folder}/ck_{mark}.pt')
		o = dict(train_seconds=time.time() - t0, step=step, shift={})
		for cond in CONDS:
			eps, _ = run_set(agent, env, sh, domain, cond, a.eval_eps, True, 3000 + s)  # same environment seeds as designs 28 / 29
			o['shift'][cond] = dict(summary=summ(eps), episodes=slim(eps))
			print('DR', s, mark, cond, {k_: round(v, 2) for k_, v in o['shift'][cond]['summary'].items()}, flush=True)
		eps, _ = run_set(agent, env, sh, domain, 'nominal', a.nom_eps, True, 3000 + s)
		o['nominal'] = dict(summary=summ(eps), episodes=slim(eps))
		print('DR', s, mark, 'nominal', {k_: round(v, 2) for k_, v in o['nominal']['summary'].items()}, flush=True)
		out['marks'][str(mark)] = o
		dump(f'{folder}/partial.json', out)

	while step <= cfg.steps:
		if step % a.eval_freq == 0:
			evaluate()
		k = draw_k(rng)
		sh.set(kvec(k))                                                      # a new simulator for every training episode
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
		log['train'].append(dict(step=step, ret=R, k=[round(float(v), 3) for v in k], **{k_: float(v) for k_, v in last.items()}))
		if marks and step > marks[0] + a.seed_steps:                         # where design 28's loop ends for this budget
			final(marks.pop(0))
	dump(f'{folder}/log.json', log)
	out['curve'], out['seconds'] = log['evals'], time.time() - t0
	dump(f'{folder}/done.json', out)
	print('DR', s, 'done', f'{out["seconds"]:.0f}s', flush=True)


def side(iv):
	lo, hi = iv['t']
	if not np.isfinite(lo):
		return '(없음)'
	return 'IRG 우위' if lo > 0 else ('무작위화 우위' if hi < 0 else '미결')


def cmd_summarize(a):
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	L = ['# 설계 30 결과 요약 (자동 생성, `d30.py summarize`)\n',
		 '구간은 seed 단위 짝 차이의 t 구간 97.5 %다. 방법, 식별 재학습, 지금 방법, 적응 없음은 설계 28, 대조 둘은 설계 29의 seed별 결과다.\n']
	S, E = {}, {}
	D = {s: ld(f'{a.out_root}/DR/s{s:02d}/{a.file}') for s in a.seeds}
	mk = {arm: str(m) for arm, m in zip(ARMS, a.marks)}
	C = {arm: {s: v['marks'][mk[arm]] for s, v in D.items() if v and mk[arm] in v['marks']} for arm in ARMS}
	C.update({c: {s: ld(f'{a.d29_root}/{c}/s{s:02d}/done.json') for s in a.seeds} for c in ('K1', 'RND')})
	C = {c: {s: v for s, v in d.items() if v} for c, d in C.items()}
	dr = [arm for arm in ARMS if len(C[arm]) >= 2]
	for cond in CONDS:
		ref = ld(f'{a.d29_root}/ref28_{cond}.json')
		if not ref or not dr:
			continue
		seeds = [s for s in a.seeds if str(s) in ref and all(s in C[c] for c in dr)]
		if len(seeds) < 2:
			continue
		ctl = [c for c in ('K1', 'RND') if all(s in C[c] for s in seeds)]
		arms = ['PRE', 'BASE', 'M', 'RKF'] + ctl + dr
		eps = {(arm, c): {s: ref[str(s)][arm][c] for s in seeds} for arm in ('PRE', 'BASE', 'M', 'RKF') for c in ('shift', 'nominal')}
		for c in ctl + dr:
			eps[(c, 'shift')] = {s: C[c][s]['shift'][cond]['episodes'] for s in seeds}
			eps[(c, 'nominal')] = {s: C[c][s]['nominal']['episodes'] for s in seeds}
		ret = lambda arm, c='shift': np.array([epm(eps[(arm, c)][s]) for s in seeds])
		pre_nom = float(ret('PRE', 'nominal').mean())
		R = S[cond] = dict(seeds=seeds, arms={}, E1={}, report={})
		L.append(f'\n## {SHORT[cond]} (seed {len(seeds)}개)\n')
		L.append('| 팔 | 바뀐 조건 return | 넘어짐 횟수 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
		L.append('|---|---|---|---|---|')
		for arm in arms:
			q = lambda k_: float(np.mean([epm(x, k_) for x in eps[(arm, 'shift')].values()]))
			nom = float(ret(arm, 'nominal').mean())
			R['arms'][arm] = dict(ret=q('ret'), nominal=nom, nominal_ratio=nom / pre_nom, **{k_: q(k_) for k_ in QUAL})
			L.append(f'| {NAME[arm]} | {q("ret"):.0f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | '
					 f'{q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | {nom:.0f} ({nom / pre_nom:.2f}) |')
		L.append('\n| 판정 E1 | 방법(게이트) − 무작위화 [t 구간 97.5 %] | 판정 |')
		L.append('|---|---|---|')
		for c in dr:
			iv = interval(ret('M') - ret(c))
			R['E1'][c] = dict(iv=iv, verdict=side(iv))
			E[(cond, c)] = (iv, R['arms'][c]['nominal_ratio'])
			L.append(f'| {NAME[c]} | {fmt(iv)} | {R["E1"][c]["verdict"]} |')
		L.append('\n| 보고 (판정 없음) | seed 단위 평균 [t 구간 97.5 %] |')
		L.append('|---|---|')
		pairs = [('RKF', c) for c in dr] + [(c, b) for c in dr for b in ('PRE', 'BASE')] + [(c, k_) for c in dr for k_ in ctl]
		for x, y in pairs + ([('DR200', 'DR100')] if len(dr) == 2 else []):
			iv = R['report'][f'{x}-{y}'] = interval(ret(x) - ret(y))
			L.append(f'| {NAME[x]} − {NAME[y]} | {fmt(iv)} |')
		L.append('\nseed별 바뀐 조건 return: ' + '; '.join(f'{NAME[arm]} ' + ', '.join(f'{v:.0f}' for v in ret(arm)) for arm in ['M', 'RKF'] + dr))
		cs = [s for s in seeds if D[s].get('curve')]
		if cs:
			n = min(len(D[s]['curve']) for s in cs)
			cur = np.array([[e_[cond]['ret'] for e_ in D[s]['curve'][:n]] for s in cs])
			steps = [e_['step'] for e_ in D[cs[0]]['curve'][:n]]
			L.append(f'\n학습 곡선 (이 조건의 return, seed {len(cs)}개 평균 (최저)): ' +
					 ', '.join(f'{st // 1000}k {m:.0f} ({lo:.0f})' for st, m, lo in zip(steps, cur.mean(0), cur.min(0))))
	if len(S) == len(CONDS):
		L.append('\n## 종합 (§5)\n')
		L.append('| 무작위화 | 평소 조건 비율 (E2, 0.9 이상이어야 보존) | ' + ' | '.join(SHORT[c] for c in CONDS) + ' | 무작위화로 충분한가 |')
		L.append('|---|---|' + '---|' * (len(CONDS) + 1))
		S['E2'], S['enough'] = {}, {}
		for c in dr:
			ratio = float(np.mean([E[(cond, c)][1] for cond in CONDS]))
			S['E2'][c] = ratio
			S['enough'][c] = bool(ratio >= V0 and all(E[(cond, c)][0]['t'][1] < MARGIN for cond in CONDS))
			L.append(f'| {NAME[c]} | {ratio:.2f} | ' + ' | '.join(S[cond]['E1'][c]['verdict'] for cond in CONDS) + f' | {"예" if S["enough"][c] else "아니오"} |')
		win = {c: all(S[cond]['E1'][c]['verdict'] == 'IRG 우위' for cond in CONDS) for c in dr}
		if any(S['enough'].values()):
			S['overall'] = '무작위화로 충분하다'
		elif all(win.values()) and len(dr) == 2:
			S['overall'] = 'IRG가 두 배 예산의 무작위화보다도 낫다'
		elif win.get('DR100'):
			S['overall'] = 'IRG가 같은 예산의 무작위화보다 낫다'
		else:
			S['overall'] = '조건별 판정'
		L.append(f'\n→ **{S["overall"]}**')
		tm = [v['train_seconds'] / 3600 for c in dr for v in C[c].values()]
		L.append(f'\n학습 시간(각 예산의 평가 시점까지): 평균 {np.mean(tm):.1f}시간 (최소 {np.min(tm):.1f}, 최대 {np.max(tm):.1f}, 공유 GPU에서 여러 개를 함께 돌린 값)')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['retrain', 'summarize'])
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--seeds', type=int, nargs='*', default=SEEDS, help='summarize: smoke tests only')
	ap.add_argument('--marks', type=int, nargs='*', default=MARKS)
	ap.add_argument('--seed_steps', type=int, default=SEED_STEPS)
	ap.add_argument('--eval_freq', type=int, default=EVAL_FREQ)
	ap.add_argument('--curve_eps', type=int, default=CURVE_EPS)
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS)
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS)
	ap.add_argument('--file', default='done.json', help='summarize: partial.json reads the runs that have only reached the first budget')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d29_root', default=D29)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	globals()['cmd_' + a.cmd](a)
