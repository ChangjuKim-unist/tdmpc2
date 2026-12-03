"""Design 29 (research/docs/design29_retrain_controls_ko.md): retraining controls without identification.

Design 28's retraining (pretrained start, 5,000 seed steps without updates, 100,000 steps, no real data, final checkpoint)
with only the simulator's per-actuator stiffness k changed:
  K1   k = 1 for every actuator (the nominal simulator): extra training alone
  RND  k_i ~ U[0, 1.5] drawn once per seed and kept fixed: any perturbed-actuator simulator
One agent per (control, seed), evaluated alone in both shifted conditions (20 episodes each) and in the nominal one (5).

  retrain   --ctrl K1|RND --seed S     one control agent + its evaluations
  export                               per-seed episodes of design 28's arms for the cells present on this server (reference)
  summarize                            registered verdicts D1 / D2 and the report tables
Smoke tests must pass --out_root (another folder) and may shorten with --steps / --seed_steps / --eval_freq / --eval_eps / ...
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import copy
import json
import os
import time
import traceback

import numpy as np
import torch

from common.buffer import Buffer

from d01 import domain_of, dump, reseed_env, run_episode, summary
from d07 import interval, verdict
from d13 import to_td
from d20 import run_set, summ
from d26 import NU
from tdmpc2 import TDMPC2

from d27 import QUAL, epm, fmt, kvec, make27

OUT, D28 = '/mnt/newssd/cjkim/td/d29', '/mnt/newssd/cjkim/td/d28'
TASK = 'quadruped-run'
CONDS = ['leg_0', 'motor_0.35']
SHORT = {'leg_0': 'quadruped 다리 하나 끊김', 'motor_0.35': 'quadruped 모터 0.35배'}
SEEDS = list(range(49, 65))
CTRLS = ['K1', 'RND']
K_LO, K_HI, K_SEED = 0.0, 1.5, 2900
STEPS, SEED_STEPS, EVAL_FREQ, CURVE_EPS = 100_000, 5_000, 20_000, 5
EVAL_EPS, NOM_EPS, SIM_EPS = 20, 5, 5
HALF = 0.5
BAD = {'motor_0.35': [51]}                                                  # report only: design 28's RKF agent that failed its in-simulator check
KEYS = ('ret',) + tuple(QUAL)
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응 + 합의)', 'M': '방법 (게이트)', 'RKF': '식별 재학습 (단독)',
		'K1': 'k = 1 대조 (단독)', 'RND': '무작위 k 대조 (단독)'}


def k_of(ctrl, s):
	if ctrl == 'K1':
		return [1.0] * NU
	return [float(v) for v in np.random.RandomState(K_SEED + s).uniform(K_LO, K_HI, NU)]


slim = lambda eps: [{k: float(e[k]) for k in KEYS} for e in eps]


def cmd_retrain(a):
	s = a.seed
	folder = f'{a.out_root}/{a.ctrl}/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	k = k_of(a.ctrl, s)
	sim = kvec(k)
	cfg, env, agent, sh = make27(TASK, compile_=True, seed=s)                # as d28.cmd_retrain
	cfg.steps = a.steps + a.seed_steps
	cfg.buffer_size = cfg.steps + 1000
	buffer, domain = Buffer(cfg), domain_of(TASK)
	log = dict(ctrl=a.ctrl, seed=s, k=k, sim=sim, args=vars(a), evals=[], train=[])
	step, t0, last = 0, time.time(), {}

	def evaluate():                                                          # record only: in both real conditions
		row = dict(step=step, seconds=time.time() - t0)
		for cond in CONDS:
			reseed_env(env, 4000 + len(log['evals']))
			sh.set(cond)
			row[cond] = summary([run_episode(agent, env, domain, True)[0] for _ in range(a.curve_eps)])
		sh.set(sim)
		log['evals'].append(row)
		dump(f'{folder}/log.json', log)
		print(a.ctrl, s, 'eval (real)', step, {c: round(row[c]['ret'], 1) for c in CONDS}, flush=True)

	sh.set(sim)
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
	out = dict(ctrl=a.ctrl, seed=s, k=k, sim=sim, train_seconds=time.time() - t0, curve=log['evals'], shift={})
	for cond in CONDS:
		eps, _ = run_set(agent, env, sh, domain, cond, a.eval_eps, True, 3000 + s)      # same environment seeds as design 28
		out['shift'][cond] = dict(summary=summ(eps), episodes=slim(eps))
		print(a.ctrl, s, cond, {k_: round(v, 2) for k_, v in out['shift'][cond]['summary'].items()}, flush=True)
	eps, _ = run_set(agent, env, sh, domain, 'nominal', a.nom_eps, True, 3000 + s)
	out['nominal'] = dict(summary=summ(eps), episodes=slim(eps))
	print(a.ctrl, s, 'nominal', {k_: round(v, 2) for k_, v in out['nominal']['summary'].items()}, flush=True)
	dump(f'{folder}/partial.json', out)
	out['insim'] = {}                                                        # in the control's own simulator (design 28 §10.2), report only
	try:
		cfg0 = copy.deepcopy(cfg)
		cfg0.compile = False                                                 # a second compiled planner in one process breaks the CUDA-graph pool
		agent0 = TDMPC2(cfg0)
		agent0.load(cfg.checkpoint)
		for name, actor in (('CTRL', agent), ('PRE', agent0)):
			eps, _ = run_set(actor, env, sh, domain, sim, a.sim_eps, True, 6000 + s)
			out['insim'][name] = dict(summary=summ(eps), episodes=slim(eps))
			print(a.ctrl, s, 'in own simulator', name, round(out['insim'][name]['summary']['ret'], 1), flush=True)
	except Exception:
		traceback.print_exc()
		out['insim'] = None
	out['seconds'] = time.time() - t0
	dump(f'{folder}/done.json', out)
	print(a.ctrl, s, 'done', f'{out["seconds"]:.0f}s', flush=True)


def cmd_export(a):
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	for cond in CONDS:
		root = f'{a.d28_root}/{TASK}__{cond}'
		if not os.path.isdir(root):
			continue
		ref = {}
		for s in SEEDS:
			ad, rk, g = ld(f'{root}/s{s:02d}/done.json'), ld(f'{root}/s{s:02d}/RKF/done.json'), ld(f'{root}/s{s:02d}/G/done.json')
			sc = ld(f'{a.d28_root}_x/simcheck/{TASK}__{cond}/s{s:02d}.json')
			if not (ad and rk and g):
				print('missing', cond, s, flush=True)
				continue
			ref[str(s)] = dict(admitted=ad['admitted'], ratio=ad['ratio'], k=ad['k'],
							   **{arm: {c: slim(src[c]['episodes']) for c in ('shift', 'nominal')}
								  for arm, src in (('PRE', ad['PRE']), ('BASE', ad['BASE']), ('RKF', rk), ('M', g))},
							   insim=({n: sc[n]['summary']['ret'] for n in ('PRE', 'RKF')} if sc else None))
		dump(f'{a.out_root}/ref28_{cond}.json', ref)
		print('exported', cond, len(ref), 'seeds ->', f'{a.out_root}/ref28_{cond}.json', flush=True)


def cmd_summarize(a):
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	L = ['# 설계 29 결과 요약 (자동 생성, `d29.py summarize`)\n',
		 '구간은 seed 단위 짝 차이의 t 구간 97.5 %다. 식별 재학습, 지금 방법, 적응 없음, 방법(게이트)의 값은 설계 28의 seed별 결과다.\n']
	S, cv = {}, {}
	C = {c: {s: ld(f'{a.out_root}/{c}/s{s:02d}/done.json') for s in a.seeds} for c in CTRLS}
	C = {c: {s: v for s, v in d.items() if v} for c, d in C.items()}
	for cond in CONDS:
		ref = ld(f'{a.out_root}/ref28_{cond}.json')
		if not ref:
			continue
		seeds = [s for s in a.seeds if str(s) in ref and all(s in C[c] for c in CTRLS)]
		if len(seeds) < 2:
			continue
		eps = {(arm, c): {s: ref[str(s)][arm][c] for s in seeds} for arm in ('PRE', 'BASE', 'M', 'RKF') for c in ('shift', 'nominal')}
		for c in CTRLS:
			eps[(c, 'shift')] = {s: C[c][s]['shift'][cond]['episodes'] for s in seeds}
			eps[(c, 'nominal')] = {s: C[c][s]['nominal']['episodes'] for s in seeds}
		ret = lambda arm, c='shift', ss=None: np.array([epm(eps[(arm, c)][s]) for s in (ss or seeds)])
		pre_nom = float(ret('PRE', 'nominal').mean())
		R = S[cond] = dict(seeds=seeds, arms={})
		L.append(f'\n## {SHORT[cond]} (seed {len(seeds)}개)\n')
		L.append('| 팔 | 바뀐 조건 return | 넘어짐 횟수 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
		L.append('|---|---|---|---|---|')
		for arm in ('PRE', 'BASE', 'M', 'RKF', 'K1', 'RND'):
			q = lambda k_: float(np.mean([epm(x, k_) for x in eps[(arm, 'shift')].values()]))
			nom = float(ret(arm, 'nominal').mean())
			R['arms'][arm] = dict(ret=q('ret'), nominal=nom, nominal_ratio=nom / pre_nom, **{k_: q(k_) for k_ in QUAL})
			L.append(f'| {NAME[arm]} | {q("ret"):.0f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | '
					 f'{q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | {nom:.0f} ({nom / pre_nom:.2f}) |')

		def d12(ss):
			out, gain = {}, float(ret('RKF', ss=ss).mean() - ret('BASE', ss=ss).mean())
			for c in CTRLS:
				iv = interval(ret('RKF', ss=ss) - ret(c, ss=ss))
				out[c] = dict(D1=iv, D1_verdict=verdict(iv, 0.0), frac=float((ret(c, ss=ss).mean() - ret('BASE', ss=ss).mean()) / gain), gain=gain)
			return out

		def cond_verdict(d):
			if all(d[c]['D1_verdict'] == '통과' and d[c]['frac'] < HALF for c in CTRLS):
				return '식별이 원인'
			if any(d[c]['frac'] >= HALF and d[c]['D1_verdict'] != '통과' for c in CTRLS):
				return '식별이 원인 아님'
			return '미결'

		d = d12(seeds)
		R.update(D=d, verdict=cond_verdict(d))
		cv[cond] = R['verdict']
		L.append(f'\n식별 재학습 − 지금 방법(이득) = {d["K1"]["gain"]:+.1f}\n')
		L.append('| 판정 | 대조 | 식별 재학습 − 대조 [t 구간 97.5 %] | D1 | 대조가 되찾은 이득 비율 (D2, 0.5 미만이어야) |')
		L.append('|---|---|---|---|---|')
		for c in CTRLS:
			L.append(f'| D1, D2 | {NAME[c]} | {fmt(d[c]["D1"])} | {d[c]["D1_verdict"]} | {d[c]["frac"]:.2f} |')
		L.append(f'\n→ 조건의 판정: **{R["verdict"]}**')

		L.append('\n| 보고 (판정 없음) | seed 수 | seed 단위 평균 [t 구간 97.5 %] |')
		L.append('|---|---|---|')
		for x, y in [(c, b) for c in CTRLS for b in ('BASE', 'PRE')] + [('M', c) for c in CTRLS] + [('RKF', 'BASE'), ('K1', 'RND')]:
			iv = R[f'{x}-{y}'] = interval(ret(x) - ret(y))
			L.append(f'| {NAME[x]} − {NAME[y]} | {len(seeds)} | {fmt(iv)} |')
		ex = [s for s in seeds if s not in BAD.get(cond, [])]
		if len(ex) < len(seeds):
			de = R['D_excl'] = d12(ex)
			R['verdict_excl'] = cond_verdict(de)
			L.append(f'\n보고만: seed {BAD[cond]}을 뺀 {len(ex)}개 seed (설계 28에서 자기 시뮬레이터 검사에 걸린 식별 재학습 agent). 이득 {de["K1"]["gain"]:+.1f}. ' +
					 '; '.join(f'{NAME[c]}: 식별 재학습 − 대조 {fmt(de[c]["D1"])} ({de[c]["D1_verdict"]}), 되찾은 비율 {de[c]["frac"]:.2f}' for c in CTRLS) +
					 f' → {R["verdict_excl"]}')
		L.append('\nseed별 바뀐 조건 return: ' + '; '.join(f'{NAME[arm]} ' + ', '.join(f'{v:.0f}' for v in ret(arm)) for arm in ('BASE', 'RKF', 'K1', 'RND')))
		for c in CTRLS:
			cur = np.array([[e_[cond]['ret'] for e_ in C[c][s]['curve']] for s in seeds])
			steps = [e_['step'] for e_ in C[c][seeds[0]]['curve']]
			L.append(f'\n재학습 곡선, {NAME[c]} (이 조건의 return, seed 평균 (최저)): ' +
					 ', '.join(f'{st // 1000}k {m:.0f} ({lo:.0f})' for st, m, lo in zip(steps, cur.mean(0), cur.min(0))))

	if C['K1'] or C['RND']:
		L.append('\n## 대조 agent의 자기 시뮬레이터 안 return (5 에피소드, 환경 seed 6000 + s, 판정 없음)\n')
		L.append('| 대조 | seed 수 | 사전학습 agent | 대조 agent | 대조 − 사전학습 [t 구간 97.5 %] | 대조가 낫지 않은 seed |')
		L.append('|---|---|---|---|---|---|')
		S['insim'] = {}
		for c in CTRLS:
			ss = [s for s in sorted(C[c]) if C[c][s].get('insim')]
			if len(ss) < 2:
				continue
			p = np.array([C[c][s]['insim']['PRE']['summary']['ret'] for s in ss])
			q = np.array([C[c][s]['insim']['CTRL']['summary']['ret'] for s in ss])
			iv = interval(q - p)
			worse = [s for s, x, y in zip(ss, q, p) if x <= y]
			S['insim'][c] = dict(pre=float(p.mean()), ctrl=float(q.mean()), diff=iv, not_better=worse)
			L.append(f'| {NAME[c]} | {len(ss)} | {p.mean():.0f} | {q.mean():.0f} | {fmt(iv)} | {worse if worse else "없음"} |')
		ss = sorted(C['RND'])
		if ss:
			L.append('\n무작위로 뽑힌 k (seed별): ' + '; '.join(f'{s}: ' + ' '.join(f'{v:.2f}' for v in C['RND'][s]['k']) for s in ss))
		tm = [v['train_seconds'] / 3600 for c in CTRLS for v in C[c].values()]
		L.append(f'\n재학습 시간: 평균 {np.mean(tm):.1f}시간 (최소 {np.min(tm):.1f}, 최대 {np.max(tm):.1f}, 공유 GPU에서 여러 개를 함께 돌린 값)')
	if len(cv) == len(CONDS):
		S['overall'] = '이득은 식별에서 온다' if all(v == '식별이 원인' for v in cv.values()) else '조건별 판정'
		L.append('\n## 종합 (§5)\n')
		L.append(', '.join(f'{SHORT[c]}: {v}' for c, v in cv.items()) + f'\n\n→ **{S["overall"]}**')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['retrain', 'export', 'summarize'])
	ap.add_argument('--ctrl', choices=CTRLS, default='K1')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--seeds', type=int, nargs='*', default=SEEDS, help='summarize: smoke tests only')
	ap.add_argument('--steps', type=int, default=STEPS)
	ap.add_argument('--seed_steps', type=int, default=SEED_STEPS)
	ap.add_argument('--eval_freq', type=int, default=EVAL_FREQ)
	ap.add_argument('--curve_eps', type=int, default=CURVE_EPS)
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS)
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS)
	ap.add_argument('--sim_eps', type=int, default=SIM_EPS)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d28_root', default=D28)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	globals()['cmd_' + a.cmd](a)
