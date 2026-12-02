"""Design 28 (research/docs/design28_confirm_identify_retrain_ko.md): confirmatory test of identify + retrain + gate.

  screen                                   stage 0: torso-mass ladder for the un-adapted planner (2 seeds x 5 episodes, no verdict)
  adapt    --cell C --seed S               stage 1: 10 real episodes, current method (BASE), per-actuator k (design 26 fit),
                                           admission test (k fitted on 8 episodes, error ratio on the 2 held-out episodes < THETA),
                                           PRE and BASE evaluated (20 shift + 5 nominal episodes)
  retrain  --cell C --seed S --arm RKF     stage 2: retraining in the simulator with the fitted k (only if admitted, or on the
                                           no-admission control seeds of the out-of-family cells), evaluated alone
  gate     --cell C --seed S               stage 2: design 27's gate, current method <-> retrained agent
  ffit     --cell C --seed S               stage 3: design 16's global identification (friction x motor x mass grid, state replay)
  retrain  --cell C --seed S --arm F       stage 3: retraining in the globally identified simulator, evaluated alone
  summarize                                registered verdicts C1-C4 and the report tables
Each command is a no-op when it does not apply to the (cell, seed), so one chain (d28_chain.sh) serves every pair.
Smoke tests must pass --out_root (another folder) and may shorten with --steps / --seed_steps / --eval_freq / --eval_eps / ...
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import copy
import glob
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from common.buffer import Buffer

import d16
from d01 import cell_parts, domain_of, dump, parse_cond, reseed_env, run_cond, run_episode, summary
from d02 import load_sim
from d06 import ConAgent
from d07 import finetune_mix, fresh, interval, verdict
from d13 import to_td
from d20 import run_set, summ
from d21 import window_error
from d25 import gate_stats
from d26 import FIT_STEPS, Transform, fit_k, quad_layout, str_window_error
from d27 import PHYS, QUAL, AgentGate, epm, fmt, kvec, make27

OUT = '/mnt/newssd/cjkim/td/d28'
HERE = os.path.dirname(os.path.abspath(__file__))
CELLS_F = os.path.join(HERE, '../results/d28/cells.json')
TASK = 'quadruped-run'
MASS_LADDER, SCREEN_BAND = [1.5, 2.0, 3.0], 0.75
SEEDS, SUB = list(range(49, 65)), list(range(49, 57))
THETA = 0.65
R_EPS, EVAL_EPS, NOM_EPS, FT_STEPS = 5, 20, 5, 2000
STEPS, SEED_STEPS, EVAL_FREQ, CURVE_EPS = 100_000, 5_000, 20_000, 5
N_FIT = 3000
MARGIN, V0 = -25.0, 0.9
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응 + 합의)', 'M': '방법 (입장 시험 + 재학습 + 게이트)', 'RKF': '재학습 단독 (입장한 seed)',
		'NOADM': '입장 시험 없음 대조 (재학습 + 게이트)', 'F': '전역 식별 + 재학습 (기준선, 단독)'}


def cells():
	base = [f'{TASK}__leg_0', f'{TASK}__motor_0.35', f'{TASK}__friction_0.15']
	mass = json.load(open(CELLS_F))['mass'] if os.path.exists(CELLS_F) else None
	return base + ([f'{TASK}__mass_{mass:g}'] if mass else []) + [f'{TASK}__nominal']


def kind_of(cell):
	return parse_cond(cell_parts(cell)[1])[0]                               # leg / motor / friction / mass / None (nominal)


def short(cell):
	k, v = parse_cond(cell_parts(cell)[1])
	return {'leg': 'quadruped 다리 하나 끊김 (계열 안)', 'motor': f'quadruped 모터 {v:g}배 (계열 안)', 'friction': f'quadruped 마찰 {v:g}배 (계열 밖)',
			'mass': f'quadruped 몸통 질량 {v:g}배 (계열 밖)', None: '변화 없음'}[k]


def forced(cell, s):
	"""No-admission control: out-of-family cells, seeds 49-56, retrained whatever the admission test says."""
	return kind_of(cell) in ('friction', 'mass') and s in SUB


def cmd_screen(a):
	cfg, env, agent, sh = make27(TASK)
	domain, out = domain_of(TASK), {}
	for cond in ['nominal'] + [f'mass_{v:g}' for v in MASS_LADDER]:
		eps = []
		for s in (1, 2):
			e, _ = run_cond(agent, env, sh, domain, cond, a.screen_eps, seed=5000 + s)
			eps += e
		out[cond] = dict(summary=summary(eps), episodes=eps)
		print(cond, {k: round(v, 2) for k, v in out[cond]['summary'].items()}, flush=True)
	r0 = out['nominal']['summary']['ret']
	q = [(v, out[f'mass_{v:g}']['summary']['ret'] / r0) for v in MASS_LADDER]
	ok = [v for v, r in q if r <= SCREEN_BAND]
	out['ratios'], out['mass'] = q, (ok[0] if ok else MASS_LADDER[-1])
	dump(f'{a.out_root}/screen.json', out)
	print('ratios', [(v, round(r, 3)) for v, r in q], '-> mass', out['mass'], flush=True)


# ----------------------------------------------------------------------------- stage 1

def cmd_adapt(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/{a.cell}/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	tau = json.load(open(PHYS))['tau']
	cfg, env, agent0, sh = make27(task)
	domain, lay = domain_of(task), quad_layout(env)
	for p in agent0.model.parameters():
		p.requires_grad_(False)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	sim = load_sim(task)
	res, t_all = dict(cell=a.cell, seed=s, tau=tau, theta=THETA, args=vars(a)), time.time()
	keep = ('obs', 'act', 'rew')

	eps1, d1 = run_set(agent0, env, sh, domain, cond, a.r_eps, False, 1000 + s)
	eps2, d2 = run_set(agent0, env, sh, domain, cond, a.r_eps, False, 2000 + s)
	data = {k: np.concatenate([d1[k], d2[k]], 0) for k in keep}
	np.savez_compressed(f'{folder}/data.npz', **{k: data[k].astype(np.float32) for k in keep},
						state=np.concatenate([d1['state'], d2['state']], 0), fallen=np.concatenate([d1['fallen'], d2['fallen']], 0))
	res['collect'] = dict(round1=summ(eps1), round2=summ(eps2))
	E = data['obs'].shape[0]
	held = [a.r_eps - 1, E - 1]                                            # last episode of each round (design 21)
	train = [e for e in range(E) if e not in held]

	# admission test: k on 8 episodes, error ratio on the 2 held-out episodes
	tf8, _ = fit_k(cfg, agent0.model, dyn0, lay, tau, {k: data[k][train] for k in keep}, s, a.fit_steps)
	es = str_window_error(agent0.model, dyn0, tf8, cfg, data['obs'][held], data['act'][held])['all']
	en = window_error(agent0.model, dyn0, None, cfg, data['obs'][held], data['act'][held])['all']
	res.update(k8=[float(v) for v in tf8.kk()], held_str=es, held_nom=en, ratio=es / en, admitted=bool(es / en < THETA))
	# identification on all 10 episodes (used for retraining and the gate)
	tf, _ = fit_k(cfg, agent0.model, dyn0, lay, tau, data, s, a.fit_steps)
	res['k'] = [float(v) for v in tf.kk()]
	print(a.cell, s, 'ratio', round(res['ratio'], 3), 'admitted', res['admitted'], 'k', [round(v, 2) for v in res['k']], flush=True)

	base, _ = finetune_mix(cfg, data, sim, s, a.ft_steps)
	torch.save(dict(BASE=base.model._dynamics.state_dict()), f'{folder}/models.pt')
	for p in base.model._dynamics.parameters():
		p.requires_grad_(False)
	for tag, actor in (('PRE', agent0), ('BASE', ConAgent(base, dyn0))):
		out = {}
		for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
			t0 = time.time()
			eps, d = run_set(actor, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
			out[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t0)
			if c == 'shift':
				np.savez_compressed(f'{folder}/rec_{tag}.npz', obs=d['obs'].astype(np.float32), act=d['act'].astype(np.float32),
									rew=d['rew'].astype(np.float32), fallen=d['fallen'])
			print(a.cell, s, tag, c, {k: round(v, 2) for k, v in out[c]['summary'].items()}, f'{out[c]["seconds"]:.0f}s', flush=True)
		res[tag] = out
		dump(f'{folder}/partial.json', res)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)
	print(a.cell, s, 'adapt done', f'{res["seconds"]:.0f}s', flush=True)


# ----------------------------------------------------------------------------- stages 2 and 3: retraining (design 16 §2.3 / design 27)

def cmd_retrain(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	root = f'{a.out_root}/{a.cell}/s{s:02d}'
	folder = f'{root}/{a.arm}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	if a.arm == 'RKF':
		ad = json.load(open(f'{root}/done.json'))
		if not (ad['admitted'] or forced(a.cell, s)):
			print(a.cell, s, 'not admitted (ratio %.3f), no retraining' % ad['ratio'], flush=True)
			return
		sim, info = kvec(ad['k']), dict(k=ad['k'], admitted=ad['admitted'], forced=forced(a.cell, s))
	else:
		if not os.path.exists(f'{root}/fit.json'):
			print(a.cell, s, 'no global fit for this pair, skip', flush=True)
			return
		b = json.load(open(f'{root}/fit.json'))['best']
		sim, info = 'fit:%g:%g:%g' % (b['friction'], b['motor'], b['mass']), dict(best=b)
	os.makedirs(folder, exist_ok=True)
	cfg, env, agent, sh = make27(task, compile_=True, seed=s)
	cfg.steps = a.steps + a.seed_steps
	cfg.buffer_size = cfg.steps + 1000
	buffer, domain = Buffer(cfg), domain_of(task)
	log = dict(cell=a.cell, arm=a.arm, sim=sim, args=vars(a), evals=[], train=[], **info)
	step, t0, last = 0, time.time(), {}

	def evaluate():                                                          # record only: in the real condition
		reseed_env(env, 4000 + len(log['evals']))
		sh.set(cond)
		eps = [run_episode(agent, env, domain, True)[0] for _ in range(a.curve_eps)]
		sh.set(sim)
		log['evals'].append(dict(step=step, seconds=time.time() - t0, **summary(eps)))
		dump(f'{folder}/log.json', log)
		print(a.cell, s, a.arm, 'eval (real)', step, {k_: round(v, 2) for k_, v in log['evals'][-1].items()}, flush=True)

	sh.set(sim)
	while step <= cfg.steps:
		if step % a.eval_freq == 0:
			evaluate()
		obs, done, R = env.reset(), False, 0.0
		tds = [to_td(env, obs)]
		while not done:
			action = agent.act(obs, t0=len(tds) == 1, eval_mode=False)       # design 07 §9: the pretrained planner seeds, no burst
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
	out = dict(cell=a.cell, seed=s, arm=a.arm, sim=sim, train_seconds=time.time() - t0, curve=log['evals'], **info)
	for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
		t1 = time.time()
		eps, rec = run_set(agent, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
		out[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t1)
		print(a.cell, s, a.arm, c, {k_: round(v, 2) for k_, v in out[c]['summary'].items()}, flush=True)
	out['seconds'] = time.time() - t0
	dump(f'{folder}/done.json', out)


def cmd_gate(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	root = f'{a.out_root}/{a.cell}/s{s:02d}'
	folder = f'{root}/G'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	if not os.path.exists(f'{root}/RKF/final.pt'):
		print(a.cell, s, 'no retrained agent, no gate', flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	ad = json.load(open(f'{root}/done.json'))
	cfg, env, agent0, sh = make27(task)
	domain, lay = domain_of(task), quad_layout(env)
	for p in agent0.model.parameters():
		p.requires_grad_(False)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	base = fresh(cfg)
	base.model._dynamics.load_state_dict(torch.load(f'{root}/models.pt', map_location='cuda')['BASE'])
	rk = fresh(cfg)
	rk.load(f'{root}/RKF/final.pt')
	tf = Transform(lay, ad['tau'], np.asarray(ad['k'], np.float32))
	tf.k.requires_grad_(False)
	gate = AgentGate(agent0, dyn0, tf, ConAgent(base, dyn0), rk)
	res, t_all = dict(cell=a.cell, seed=s, k=ad['k'], admitted=ad['admitted'], args=vars(a)), time.time()
	for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
		t0 = time.time()
		gate.episodes, gate.err = [], []
		eps, _ = run_set(gate, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
		g = gate_stats(gate.episodes)
		e = np.array([np.mean(x, 0) for x in gate.err])
		res[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t0, gate=g,
					  gate_mean={k_: float(np.nanmean([x[k_] for x in g])) for k_ in ('on', 'on_all', 'switches')},
					  err_nom=float(e[:, 0].mean()), err_str=float(e[:, 1].mean()))
		print(a.cell, s, 'GATE', c, {k_: round(v, 2) for k_, v in res[c]['summary'].items()}, res[c]['gate_mean'],
			  'err nom/str', round(res[c]['err_nom'], 5), round(res[c]['err_str'], 5), f'{res[c]["seconds"]:.0f}s', flush=True)
		dump(f'{folder}/partial.json', res)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)


def cmd_ffit(a):
	"""Design 16 cmd_fit on this design's data (no CUDA in this process: the pool is forked)."""
	task, cond = cell_parts(a.cell)
	s = a.seed
	root = f'{a.out_root}/{a.cell}/s{s:02d}'
	if kind_of(a.cell) is None or s not in SUB or os.path.exists(f'{root}/fit.json'):
		print(a.cell, s, 'no global fit for this pair (or exists)', flush=True)
		return
	d = np.load(f'{root}/data.npz')
	E, T = d['act'].shape[:2]
	idx = np.random.RandomState(100 + s).choice(E * T, size=min(a.n_fit, E * T), replace=False)
	e, t = idx // T, idx % T
	S, A = d['state'][e, t], d['act'][e, t].astype(np.float32)
	O0, O1 = d['obs'][e, t].astype(np.float32), d['obs'][e, t + 1].astype(np.float32)
	sd = np.maximum((O1 - O0).std(0), 1e-3).astype(np.float32)
	d16._FD = (S, A, O1, sd)
	G = d16.GRID
	combos = [(f, k, m) for f in G['friction'] for k in G['motor'] for m in G['mass']]
	t0 = time.time()
	with mp.get_context('fork').Pool(a.workers, initializer=d16._finit, initargs=(task,)) as pool:
		res = pool.map(d16._fjob, combos, chunksize=1)
	res.sort(key=lambda r: r[1])
	best, emin = res[0][0], res[0][1]
	near = [dict(friction=c[0], motor=c[1], mass=c[2], err=e_) for c, e_, _ in res if e_ <= d16.NEAR * emin]
	out = dict(cell=a.cell, seed=s, n=len(S), best=dict(friction=best[0], motor=best[1], mass=best[2], err=emin), true=d16.true_params(cond),
			   near=near, grid=[dict(friction=c[0], motor=c[1], mass=c[2], err=e_) for c, e_, _ in res], seconds=time.time() - t0)
	dump(f'{root}/fit.json', out)
	print(a.cell, s, 'global fit best', out['best'], 'true', out['true'], 'near', len(near), f'{out["seconds"]:.0f}s', flush=True)


# ----------------------------------------------------------------------------- summary (registered analysis, design 28 §5)

def cmd_summarize(a):
	L = ['# 설계 28 결과 요약 (자동 생성, `d28.py summarize`)\n', f'구간은 seed 단위 짝 차이의 t 구간 97.5 %다. 입장 기준 θ = {THETA}.\n']
	S, c1, c2, c3 = {}, {}, {}, {}
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	for cell in cells():
		AD = {s: ld(f'{a.out_root}/{cell}/s{s:02d}/done.json') for s in SEEDS}
		AD = {s: v for s, v in AD.items() if v}
		if not AD:
			continue
		seeds = sorted(AD)
		sub = {arm: {s: ld(f'{a.out_root}/{cell}/s{s:02d}/{arm}/done.json') for s in seeds} for arm in ('RKF', 'G', 'F')}
		sub = {arm: {s: v for s, v in d.items() if v} for arm, d in sub.items()}
		adm = [s for s in seeds if AD[s]['admitted']]
		missing = [s for s in adm if s not in sub['G']]
		C = S[cell] = dict(seeds=seeds, admitted=adm, ratio={s: AD[s]['ratio'] for s in seeds}, missing_gate=missing)
		eps = {}
		for c in ('shift', 'nominal'):
			eps[('PRE', c)] = {s: AD[s]['PRE'][c]['episodes'] for s in seeds}
			eps[('BASE', c)] = {s: AD[s]['BASE'][c]['episodes'] for s in seeds}
			eps[('M', c)] = {s: (sub['G'][s][c]['episodes'] if s in adm else AD[s]['BASE'][c]['episodes']) for s in seeds if s not in missing}
			eps[('RKF', c)] = {s: sub['RKF'][s][c]['episodes'] for s in adm if s in sub['RKF']}
			eps[('NOADM', c)] = {s: sub['G'][s][c]['episodes'] for s in seeds if forced(cell, s) and s in sub['G']}
			eps[('F', c)] = {s: v[c]['episodes'] for s, v in sub['F'].items()}
		ret = lambda arm, c='shift', ss=None: np.array([epm(eps[(arm, c)][s]) for s in (ss if ss is not None else sorted(eps[(arm, c)]))])
		pre_nom = float(ret('PRE', 'nominal').mean())
		ms = sorted(eps[('M', 'shift')])
		r = np.array([AD[s]['ratio'] for s in seeds])

		L.append(f'\n## {short(cell)}\n')
		L.append(f'입장 시험: 비 {r.min():.2f}–{r.max():.2f} (평균 {r.mean():.2f}), 입장 {len(adm)} / {len(seeds)}' +
				 (f' (seed {adm})' if 0 < len(adm) < len(seeds) else '') + (f'. **게이트 결과가 없는 입장 seed: {missing}**' if missing else '') + '\n')
		L.append('| 팔 | seed 수 | 바뀐 조건 return | 넘어짐 횟수 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
		L.append('|---|---|---|---|---|---|')
		C['arms'] = {}
		for arm in ('PRE', 'BASE', 'M', 'RKF', 'NOADM', 'F'):
			e = eps[(arm, 'shift')]
			if not e:
				continue
			q = lambda k_: float(np.mean([epm(x, k_) for x in e.values()]))
			nom = float(ret(arm, 'nominal').mean())
			C['arms'][arm] = dict(n=len(e), seeds=sorted(e), ret=q('ret'), nominal=nom, nominal_ratio=nom / pre_nom, **{k_: q(k_) for k_ in QUAL})
			L.append(f'| {NAME[arm]} | {len(e)} | {q("ret"):.0f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | '
					 f'{q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | {nom:.0f} ({nom / pre_nom:.2f}) |')

		L.append('\n| 판정 | 비교 | 한계 | seed 단위 평균 [t 구간 97.5 %] | 결과 |')
		L.append('|---|---|---|---|---|')
		kind = kind_of(cell)
		iv_b, iv_p = interval(ret('M') - ret('BASE', ss=ms)), interval(ret('M') - ret('PRE', ss=ms))
		same = not adm
		if kind in ('leg', 'motor'):
			c1[cell] = verdict(iv_b, 0.0)
			L.append(f'| C1 이득 | 방법 − 지금 방법 | 0 | {fmt(iv_b)} | {c1[cell]} |')
		if kind is not None:
			vp = verdict(iv_p, MARGIN)
			vb = '통과' if same else verdict(iv_b, MARGIN)
			c2[cell] = '통과' if vp == vb == '통과' else ('실패' if '실패' in (vp, vb) else '미결')
			L.append(f'| C2 해 없음 | 방법 − 적응 없음 | {MARGIN:.0f} | {fmt(iv_p)} | {vp} |')
			L.append(f'| C2 해 없음 | 방법 − 지금 방법 | {MARGIN:.0f} | ' + ('0 (입장한 seed 없음, 같은 controller)' if same else fmt(iv_b)) + f' | {vb} |')
			ratio = float(ret('M', 'nominal').mean() / ret('PRE', 'nominal', ss=ms).mean())
			c3[cell] = '만족' if ratio >= V0 else '불만족'
			L.append(f'| C3 보존 | 방법의 평소 조건 return / 적응 없음의 평소 조건 return | {V0} 이상 | {ratio:.2f} | {c3[cell]} |')
			C.update(C2=c2[cell], C2_pre=iv_p, C2_base=iv_b, C3=ratio, C3_verdict=c3[cell])
		else:
			ok = (not adm) or iv_p['t'][0] > MARGIN
			S['C4'] = '만족' if ok else '불만족'
			L.append(f'| C4 변화 없음 | 입장한 seed 수 (있으면 방법 − 적응 없음) | 0개, 또는 아래 끝 > {MARGIN:.0f} | {len(adm)}개' +
					 (f', {fmt(iv_p)}' if adm else '') + f' | {S["C4"]} |')
		C.update(M_BASE=iv_b, M_PRE=iv_p, C1=c1.get(cell))

		rows = []
		if eps[('RKF', 'shift')]:
			ss = sorted(eps[('RKF', 'shift')])
			rows += [('RKF', 'BASE', ss), ('M', 'RKF', [s for s in ss if s in ms])]
		if eps[('NOADM', 'shift')]:
			ss = sorted(eps[('NOADM', 'shift')])
			rows += [('NOADM', 'BASE', ss), ('NOADM', 'PRE', ss)]
		if eps[('F', 'shift')]:
			ss = [s for s in sorted(eps[('F', 'shift')]) if s in ms]
			rows += [('F', 'M', ss), ('F', 'BASE', ss), ('F', 'PRE', ss)]
		rows.append(('BASE', 'PRE', seeds))
		L.append('\n| 보고 (판정 없음) | seed 수 | seed 단위 평균 [t 구간 97.5 %] |')
		L.append('|---|---|---|')
		for x, y, ss in rows:
			if len(ss) < 2:
				continue
			iv = C[f'{x}-{y}'] = interval(ret(x, ss=ss) - ret(y, ss=ss))
			L.append(f'| {NAME[x]} − {NAME[y]} | {len(ss)} | {fmt(iv)} |')
		L.append('\nseed별 바뀐 조건 return: ' + '; '.join(f'{NAME[arm]} ' + ', '.join(f'{v:.0f}' for v in ret(arm))
															for arm in ('BASE', 'M', 'RKF', 'NOADM', 'F') if eps[(arm, 'shift')]))
		kf = np.array([AD[s]['k'] for s in seeds])
		C['k_mean'] = [float(v) for v in kf.mean(0)]
		L.append('\n맞춘 k (10 에피소드, seed 평균): ' + ', '.join(f'{m:.2f}' for m in kf.mean(0)))
		if sub['G']:
			C['gate'] = {}
			L.append('\n| 게이트 | seed 수 | 켜진 비율 (켤 수 있는 스텝) | 에피소드당 바꾼 횟수 | 평소 모델 오차 | 구조 모델 오차 |')
			L.append('|---|---|---|---|---|---|')
			for c, nm in (('shift', '바뀐 조건'), ('nominal', '평소 조건')):
				g = C['gate'][c] = {k_: float(np.mean([v[c]['gate_mean'][k_] for v in sub['G'].values()])) for k_ in ('on', 'switches')}
				g.update(err_nom=float(np.mean([v[c]['err_nom'] for v in sub['G'].values()])), err_str=float(np.mean([v[c]['err_str'] for v in sub['G'].values()])))
				L.append(f'| {nm} | {len(sub["G"])} | {g["on"]:.2f} | {g["switches"]:.1f} | {g["err_nom"]:.5f} | {g["err_str"]:.5f} |')
		for arm in ('RKF', 'F'):
			if sub[arm]:
				cv = np.array([[e_['ret'] for e_ in v['curve']] for v in sub[arm].values()])
				steps = [e_['step'] for e_ in next(iter(sub[arm].values()))['curve']]
				L.append(f'\n재학습 곡선, {NAME[arm]} (진짜 조건 return, seed 평균 (최저)): ' +
						 ', '.join(f'{st // 1000}k {m:.0f} ({lo:.0f})' for st, m, lo in zip(steps, cv.mean(0), cv.min(0))))
		if sub['F']:
			C['F_best'] = {s: v['best'] for s, v in sub['F'].items()}
			L.append('\n전역 식별이 고른 값 (마찰, 모터, 질량): ' + '; '.join(f'seed {s}: {v["best"]["friction"]:g}, {v["best"]["motor"]:g}, {v["best"]["mass"]:g}'
																		for s, v in sorted(sub['F'].items())))

	shift_cells = [c for c in cells() if kind_of(c) is not None]
	if all(c in S for c in cells()):
		ok = (all(c1.get(c) == '통과' for c in shift_cells if kind_of(c) in ('leg', 'motor')) and all(c2.get(c) == '통과' for c in shift_cells)
			  and all(c3.get(c) == '만족' for c in shift_cells) and S.get('C4') == '만족')
		S['overall'] = '확인됨' if ok else '확인 안 됨'
		L.append('\n## 종합 (§5)\n')
		L.append('C1: ' + ', '.join(f'{short(c)} {v}' for c, v in c1.items()))
		L.append('\nC2: ' + ', '.join(f'{short(c)} {v}' for c, v in c2.items()))
		L.append('\nC3: ' + ', '.join(f'{short(c)} {v}' for c, v in c3.items()))
		L.append(f'\nC4: {S.get("C4")}')
		L.append(f'\n→ **{S["overall"]}**')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['screen', 'adapt', 'retrain', 'gate', 'ffit', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--arm', choices=['RKF', 'F'], default='RKF')
	ap.add_argument('--r_eps', type=int, default=R_EPS)
	ap.add_argument('--ft_steps', type=int, default=FT_STEPS)
	ap.add_argument('--fit_steps', type=int, default=FIT_STEPS)
	ap.add_argument('--steps', type=int, default=STEPS)
	ap.add_argument('--seed_steps', type=int, default=SEED_STEPS)
	ap.add_argument('--eval_freq', type=int, default=EVAL_FREQ)
	ap.add_argument('--curve_eps', type=int, default=CURVE_EPS)
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS)
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS)
	ap.add_argument('--screen_eps', type=int, default=5)
	ap.add_argument('--n_fit', type=int, default=N_FIT)
	ap.add_argument('--workers', type=int, default=12)
	ap.add_argument('--smoke_sub', action='store_true', help='smoke tests only: treat --seed as one of the baseline / control seeds')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	if a.smoke_sub:
		assert a.out_root != OUT
		SUB.append(a.seed)
		SEEDS.append(a.seed)
	globals()['cmd_' + a.cmd](a)
