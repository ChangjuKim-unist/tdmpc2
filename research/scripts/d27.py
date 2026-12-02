"""Design 27 (research/docs/design27_identify_retrain_ko.md): identify per-actuator servo stiffness with the actuator-equivalence
transform (design 26's fitted k, from 10 real episodes), retrain the whole agent in the simulator with that k (design 16's
procedure: pretrained start, 5,000 seed steps without updates, then one update per step, 100,000 steps, no real data), deploy.

  check                                    kvec with the true k equals the condition's simulator model (code check)
  retrain  --cell C --seed S --arm RKF|RKT one retraining (RKF: fitted k of this seed, RKT: true k) + 20 shift / 5 nominal episodes
  gate     --cell C --seed S               GATE: current method (design 21 BASE, consensus) <-> RKF agent, switched by the 50-window
                                           mean of the 3-step latent error of the pretrained model in raw vs T_k-rewritten coordinates
  summarize                                tables and the registered verdicts R1-R3 (PRE / BASE from design 21, ORA via d20.denom)

Smoke tests must pass --out_root (another folder) and may shorten with --steps / --seed_steps / --eval_freq / --eval_eps / --nom_eps.
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import collections
import copy
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.buffer import Buffer

from d01 import cell_parts, domain_of, dump, make, phys_of, reseed_env, run_episode, summary
from d06 import ConAgent
from d07 import fresh, interval, verdict
from d13 import to_td
from d16 import DelayEnv, Shifter16
from d20 import denom, run_set, summ
from d25 import gate_stats
from d26 import NU, Transform, quad_layout, true_k

OUT = '/mnt/newssd/cjkim/td/d27'
D21 = '/mnt/newssd/cjkim/td/d21'
HERE = os.path.dirname(os.path.abspath(__file__))
KHAT = os.path.join(HERE, '../results/d27/khat.json')
PHYS = os.path.join(HERE, '../results/d26/physics.json')            # design 26 S0: tau_e fixed to 0.100
CELLS = ['quadruped-run__leg_0', 'quadruped-run__motor_0.35']
SHORT = {'quadruped-run__leg_0': 'quadruped 다리 하나 끊김', 'quadruped-run__motor_0.35': 'quadruped 모터 0.35배'}
STEPS, SEED_STEPS, EVAL_FREQ, CURVE_EPS = 100_000, 5_000, 20_000, 5
EVAL_EPS, NOM_EPS = 20, 5
H, K = 3, 50
MARGIN, FRAC, V0 = -25.0, 0.7, 0.9
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응 + 합의)', 'RKF': '맞춘 k 재학습 (단독)', 'RKT': '참값 k 재학습 (단독)',
		'GATE': '게이트 (지금 방법 ↔ 맞춘 k 재학습)', 'ORA': '정확한 dynamics 합의'}
QUAL = ('falls', 'fallen_frac', 'smooth', 'effort', 'angvel_rms')
fmt = lambda iv: f'{iv["mean"]:+.1f} [{iv["t"][0]:+.1f}, {iv["t"][1]:+.1f}]'
epm = lambda eps, k='ret': float(np.mean([e[k] for e in eps]))


class Shifter27(Shifter16):
	"""Shifter16 plus 'kvec:k1,...,k12': gain and bias of actuator i scaled by k_i (the operation of the motor / leg conditions)."""

	def set(self, cond):
		if isinstance(cond, str) and cond.startswith('kvec:'):
			k = np.array([float(v) for v in cond[5:].split(',')])
			super().set('nominal')
			assert len(k) == len(self.o['gain'])
			self.p.model.actuator_gainprm[:, 0] = self.o['gain'] * k
			self.p.model.actuator_biasprm[:, 0:3] = self.o['bias'] * k[:, None]
			return
		super().set(cond)


def make27(task, compile_=False, seed=1):
	cfg, env, agent = make(task, compile_=compile_, seed=seed)
	env = DelayEnv(env)
	return cfg, env, agent, Shifter27(phys_of(env), task, env)


def kvec(k):
	return 'kvec:' + ','.join('%.6f' % float(v) for v in k)


def k_of(cell, s, arm):
	task, cond = cell_parts(cell)
	if arm == 'RKT':
		return [float(v) for v in true_k(task, cond)]
	return [float(v) for v in json.load(open(KHAT))[cell][str(s)]]


def cmd_check(a):
	for cell in CELLS:
		task, cond = cell_parts(cell)
		cfg, env, agent, sh = make27(task)
		m = phys_of(env).model
		sh.set(cond)
		g, b = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
		sh.set(kvec(true_k(task, cond)))
		d = max(float(np.abs(m.actuator_gainprm - g).max()), float(np.abs(m.actuator_biasprm - b).max()))
		sh.set('nominal')
		d0 = float(np.abs(m.actuator_gainprm - g).max())
		print(cell, 'kvec(true k) vs condition: max abs diff', d, '| nominal vs condition', d0, flush=True)
		assert d == 0 and d0 > 0
		for s in range(1, 9):
			assert len(k_of(cell, s, 'RKF')) == NU


# ----------------------------------------------------------------------------- retraining (design 16 §2.3 with a per-actuator k)

def cmd_retrain(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/R/{a.cell}/s{s:02d}/{a.arm}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	k = k_of(a.cell, s, a.arm)
	sim = kvec(k)
	cfg, env, agent, sh = make27(task, compile_=True, seed=s)
	cfg.steps = a.steps + a.seed_steps
	cfg.buffer_size = cfg.steps + 1000
	buffer, domain = Buffer(cfg), domain_of(task)
	log = dict(cell=a.cell, arm=a.arm, k=k, sim=sim, args=vars(a), evals=[], train=[])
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
			obs, reward, done, info = env.step(action)
			tds.append(to_td(env, obs, action, reward))
			R += float(reward)
			if step >= a.seed_steps and buffer.num_eps > 0:
				last = agent.update(buffer)
			step += 1
		buffer.add(torch.cat(tds))
		log['train'].append(dict(step=step, ret=R, **{k_: float(v) for k_, v in last.items()}))
	agent.save(f'{folder}/final.pt')
	dump(f'{folder}/log.json', log)
	out = dict(cell=a.cell, seed=s, arm=a.arm, k=k, sim=sim, train_seconds=time.time() - t0, curve=log['evals'])
	for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
		t1 = time.time()
		eps, rec = run_set(agent, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
		out[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t1)
		if c == 'shift':
			np.savez_compressed(f'{folder}/rec.npz', obs=rec['obs'].astype(np.float32), act=rec['act'].astype(np.float32),
								rew=rec['rew'].astype(np.float32), fallen=rec['fallen'])
		print(a.cell, s, a.arm, c, {k_: round(v, 2) for k_, v in out[c]['summary'].items()}, flush=True)
	out['seconds'] = time.time() - t0
	dump(f'{folder}/done.json', out)


# ----------------------------------------------------------------------------- gate (design 25's rule, switching whole agents)

class AgentGate:
	"""off: the current method (consensus planner); on: the retrained agent. Judge: the frozen pretrained encoder and dynamics,
	3-step latent error on raw observations / actions vs on T_k-rewritten observations / commands, mean over the last K windows."""

	def __init__(self, agent0, dyn0, tf, off_actor, on_actor):
		self.agent0, self.dyn0, self.tf, self.off_actor, self.on_actor = agent0, dyn0, tf, off_actor, on_actor
		self.on, self.episodes, self.err = False, [], []

	@torch.no_grad()
	def _errs(self, obs, acts):
		m, tf, rho = self.agent0.model, self.tf, self.agent0.cfg.rho
		zs, zt = m.encode(obs, None), m.encode(tf.obs(obs), None)
		z, zz, en, es = zs[0], zt[0], 0.0, 0.0
		for t in range(H):
			z = self.dyn0(torch.cat([z, acts[t]], dim=-1))
			en = en + rho ** t * F.mse_loss(z, zs[t + 1])
			zz = self.dyn0(torch.cat([zz, tf.e(acts[t], tf.s(obs[t]))], dim=-1))
			es = es + rho ** t * F.mse_loss(zz, zt[t + 1])
		return float(en) / H, float(es) / H

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False):
		if t0:
			self.oh, self.ah = [], []
			self.qn, self.qs = collections.deque(maxlen=K), collections.deque(maxlen=K)
			self.on = False
			self.episodes.append([])
			self.err.append([])
		self.oh.append(obs.to('cuda').float().unsqueeze(0))
		t = len(self.oh) - 1
		if t >= H:
			j = t - H
			en, es = self._errs(torch.stack(self.oh[j:j + H + 1]), torch.stack(self.ah[j:j + H]))
			self.qn.append(en)
			self.qs.append(es)
			self.err[-1].append((en, es))
		on = len(self.qs) == K and float(np.mean(self.qs)) < float(np.mean(self.qn))
		switched = t0 or on != self.on
		self.on = on
		a = (self.on_actor if on else self.off_actor).act(obs, t0=switched, eval_mode=eval_mode)
		self.ah.append(a.to('cuda').reshape(1, -1).float())
		self.episodes[-1].append(bool(on))
		return a


def cmd_gate(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/G/{a.cell}/s{s:02d}'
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
	base = fresh(cfg)
	base.model._dynamics.load_state_dict(torch.load(f'{a.d21_root}/{a.cell}/s{s:02d}/models.pt', map_location='cuda')['BASE'])
	rk = fresh(cfg)
	rk.load(f'{a.out_root}/R/{a.cell}/s{s:02d}/RKF/final.pt')
	k = k_of(a.cell, s, 'RKF')
	tf = Transform(lay, tau, np.asarray(k, np.float32))
	tf.k.requires_grad_(False)
	gate = AgentGate(agent0, dyn0, tf, ConAgent(base, dyn0), rk)
	res, t_all = dict(cell=a.cell, seed=s, tau=tau, k=k, args=vars(a)), time.time()
	for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
		t0 = time.time()
		gate.episodes, gate.err = [], []
		eps, _ = run_set(gate, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
		g = gate_stats(gate.episodes)
		e = np.array([np.mean(x, 0) for x in gate.err])                     # per episode: mean (nominal-model error, structural-model error)
		res[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t0, gate=g,
					  gate_mean={k_: float(np.nanmean([x[k_] for x in g])) for k_ in ('on', 'on_all', 'switches')},
					  err_nom=float(e[:, 0].mean()), err_str=float(e[:, 1].mean()))
		np.savez_compressed(f'{folder}/gate_{c}.npz', **{f'ep{i}': np.asarray(f, bool) for i, f in enumerate(gate.episodes)})
		print(a.cell, s, 'GATE', c, {k_: round(v, 2) for k_, v in res[c]['summary'].items()}, res[c]['gate_mean'],
			  'err nom/str', round(res[c]['err_nom'], 5), round(res[c]['err_str'], 5), f'{res[c]["seconds"]:.0f}s', flush=True)
		dump(f'{folder}/partial.json', res)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)


# ----------------------------------------------------------------------------- summary (registered analysis, design 27 §4)

def cmd_summarize(a):
	L = ['# 설계 27 결과 요약 (자동 생성, `d27.py summarize`)\n',
		 '구간은 seed 단위 짝 차이의 t 구간 97.5 %다. 적응 없음과 지금 방법은 설계 21, 정확한 dynamics 합의는 설계 20(다리)과 설계 08(모터)의 같은 seed 값이다.\n']
	S, r1 = {}, {}
	for cell in CELLS:
		R = {arm: {int(os.path.basename(os.path.dirname(os.path.dirname(f)))[1:]): json.load(open(f))
				   for f in sorted(glob.glob(f'{a.out_root}/R/{cell}/s*/{arm}/done.json'))} for arm in ('RKF', 'RKT')}
		G = {int(os.path.basename(os.path.dirname(f))[1:]): json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/G/{cell}/s*/done.json'))}
		seeds = sorted(R['RKF'])
		if not seeds:
			continue
		d21 = {s: json.load(open(f'{a.d21_root}/{cell}/s{s:02d}/done.json')) for s in seeds}
		C = S[cell] = dict(seeds=seeds, seeds_RKT=sorted(R['RKT']), seeds_GATE=sorted(G))
		eps = {('PRE', c): {s: d21[s]['PRE'][c]['episodes'] for s in seeds} for c in ('shift', 'nominal')}
		eps.update({('BASE', c): {s: d21[s]['BASE'][c]['episodes'] for s in seeds} for c in ('shift', 'nominal')})
		for arm in ('RKF', 'RKT'):
			eps.update({(arm, c): {s: r[c]['episodes'] for s, r in R[arm].items()} for c in ('shift', 'nominal')})
		eps.update({('GATE', c): {s: g[c]['episodes'] for s, g in G.items()} for c in ('shift', 'nominal')})
		ret = lambda arm, c='shift', ss=None: np.array([epm(eps[(arm, c)][s]) for s in (ss or sorted(eps[(arm, c)]))])
		pre_nom = float(ret('PRE', 'nominal').mean())

		L.append(f'\n## {SHORT[cell]}\n')
		L.append('| 팔 | seed 수 | 바뀐 조건 return | 넘어짐 횟수 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
		L.append('|---|---|---|---|---|---|')
		C['arms'] = {}
		for arm in ('PRE', 'BASE', 'RKF', 'RKT', 'GATE'):
			if not eps[(arm, 'shift')]:
				continue
			q = lambda k_: float(np.mean([epm(e, k_) for e in eps[(arm, 'shift')].values()]))
			nom = float(ret(arm, 'nominal').mean())
			C['arms'][arm] = dict(n=len(eps[(arm, 'shift')]), ret=q('ret'), nominal=nom, nominal_ratio=nom / pre_nom, **{k_: q(k_) for k_ in QUAL})
			L.append(f'| {NAME[arm]} | {len(eps[(arm, "shift")])} | {q("ret"):.0f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | '
					 f'{q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | {nom:.0f} ({nom / pre_nom:.2f}) |')
		ora = {s: denom(cell, s) for s in seeds}
		has_ora = all(v is not None for v in ora.values())
		if has_ora:
			C['ORA'] = float(np.mean(list(ora.values())))
			L.append(f'| {NAME["ORA"]} (seed당 2 에피소드) | {len(seeds)} | {C["ORA"]:.0f} | – | – | – |')

		L.append('\n| 판정 | 비교 (바뀐 조건 return) | 한계 | seed 단위 평균 [t 구간 97.5 %] | 결과 |')
		L.append('|---|---|---|---|---|')
		iv1 = interval(ret('RKF') - ret('BASE', ss=seeds))
		v1 = r1[cell] = verdict(iv1, 0.0)
		L.append(f'| R1 이득 | {NAME["RKF"]} − {NAME["BASE"]} | 0 | {fmt(iv1)} | {v1} |')
		iv2 = interval(ret('RKF') - ret('PRE', ss=seeds))
		v2 = verdict(iv2, MARGIN)
		L.append(f'| R2 해 없음 | {NAME["RKF"]} − {NAME["PRE"]} | {MARGIN:.0f} | {fmt(iv2)} | {v2} |')
		C.update(R1=iv1, R1_verdict=v1, R2=iv2, R2_verdict=v2)
		if G:
			gs = sorted(G)
			iv3 = interval((ret('GATE') - ret('BASE', ss=gs)) - FRAC * (ret('RKF', ss=gs) - ret('BASE', ss=gs)))
			v3 = verdict(iv3, 0.0) if v1 == '통과' else '(R1이 통과하지 않아 판정하지 않음)'
			ratio = float(ret('GATE', 'nominal').mean() / ret('PRE', 'nominal', ss=gs).mean())
			v3b = ('만족' if ratio >= V0 else '불만족') if v1 == '통과' else '(R1이 통과하지 않아 판정하지 않음)'
			L.append(f'| R3 (a) 게이트 이득 유지 | (게이트 − 지금 방법) − {FRAC} × (맞춘 k 재학습 − 지금 방법) | 0 | {fmt(iv3)} | {v3} |')
			L.append(f'| R3 (b) 게이트 보존 | 게이트 평소 조건 return / 적응 없음 평소 조건 return | {V0} 이상 | {ratio:.2f} | {v3b} |')
			C.update(R3a=iv3, R3a_verdict=v3, R3b=ratio, R3b_verdict=v3b)

		L.append('\n| 보고 (판정 없음) | seed | seed 단위 평균 [t 구간 97.5 %] |')
		L.append('|---|---|---|')
		ts = sorted(R['RKT'])
		pairs = [('RKF', 'PRE', seeds), ('BASE', 'PRE', seeds)]
		if ts:
			pairs += [('RKT', 'BASE', ts), ('RKF', 'RKT', ts), ('RKF', 'BASE', ts)]
		if G:
			pairs += [('GATE', 'BASE', sorted(G)), ('GATE', 'RKF', sorted(G)), ('GATE', 'PRE', sorted(G))]
		for x, y, ss in pairs:
			iv = C[f'{x}-{y}/{len(ss)}'] = interval(ret(x, ss=ss) - ret(y, ss=ss))
			L.append(f'| {NAME[x]} − {NAME[y]} | {ss[0]}–{ss[-1]} | {fmt(iv)} |')
		if has_ora:
			o = np.array([ora[s] for s in seeds])
			gap = float((o - ret('BASE', ss=seeds)).mean())
			C['closed'] = {'RKF': float((ret('RKF') - ret('BASE', ss=seeds)).mean() / gap)}
			txt = f'맞춘 k 재학습 {C["closed"]["RKF"]:.2f}'
			if G:
				C['closed']['GATE'] = float((ret('GATE') - ret('BASE', ss=sorted(G))).mean() / gap)
				txt += f', 게이트 {C["closed"]["GATE"]:.2f}'
			L.append(f'\n닫은 비율 (팔 − 지금 방법) / (정확한 dynamics 합의 − 지금 방법), 격차 {gap:+.0f}: {txt}.')
		L.append('\nseed별 바뀐 조건 return: ' + '; '.join(
			f'{NAME[arm]} ' + ', '.join(f'{v:.0f}' for v in ret(arm)) for arm in ('BASE', 'RKF', 'RKT', 'GATE') if eps[(arm, 'shift')]))

		L.append('\n재학습 곡선 (진짜 바뀐 조건 return, 5 에피소드, seed 평균. 기록만)\n')
		steps = [e['step'] for e in R['RKF'][seeds[0]]['curve']]
		L.append('| 팔 | ' + ' | '.join(f'{st // 1000}k' for st in steps) + ' | 학습 시간 (시간) |')
		L.append('|---|' + '---|' * (len(steps) + 1))
		C['curve'] = {}
		for arm in ('RKF', 'RKT'):
			if not R[arm]:
				continue
			cv = np.array([[e['ret'] for e in r['curve']] for r in R[arm].values()])
			C['curve'][arm] = dict(steps=steps, mean=[float(v) for v in cv.mean(0)], min=[float(v) for v in cv.min(0)])
			hrs = float(np.mean([r['train_seconds'] for r in R[arm].values()])) / 3600
			L.append(f'| {NAME[arm]} | ' + ' | '.join(f'{m:.0f} (최저 {lo:.0f})' for m, lo in zip(cv.mean(0), cv.min(0))) + f' | {hrs:.1f} |')

		kf = np.array([R['RKF'][s]['k'] for s in seeds])
		kt = np.array(true_k(*cell_parts(cell)))
		C['k'] = dict(true=[float(v) for v in kt], mean=[float(v) for v in kf.mean(0)], sd=[float(v) for v in kf.std(0, ddof=1)] if len(seeds) > 1 else None)
		L.append('\n맞춘 k (설계 26, seed 평균): ' + ', '.join(f'{m:.2f}' for m in kf.mean(0)) + ' / 참값: ' + ', '.join(f'{v:g}' for v in kt))
		if G:
			gm = lambda c, k_: float(np.mean([g[c]['gate_mean'][k_] for g in G.values()]))
			C['gate'] = {c: dict(on=gm(c, 'on'), switches=gm(c, 'switches'), err_nom=float(np.mean([g[c]['err_nom'] for g in G.values()])),
								 err_str=float(np.mean([g[c]['err_str'] for g in G.values()]))) for c in ('shift', 'nominal')}
			L.append('\n| 게이트 | 켜진 비율 (켤 수 있는 스텝) | 에피소드당 바꾼 횟수 | 평소 모델 오차 | 구조 모델 오차 |')
			L.append('|---|---|---|---|---|')
			for c, nm in (('shift', '바뀐 조건'), ('nominal', '평소 조건')):
				g = C['gate'][c]
				L.append(f'| {nm} | {g["on"]:.2f} | {g["switches"]:.1f} | {g["err_nom"]:.5f} | {g["err_str"]:.5f} |')

	if len(r1) == len(CELLS):
		n_pass = sum(v == '통과' for v in r1.values())
		r2_fail = any(S[c]['R2_verdict'] == '실패' for c in CELLS)
		overall = '가능성 있음' if n_pass == len(CELLS) and not r2_fail else ('부분' if n_pass == 1 else '이 형태로는 안 됨')
		S['overall'] = overall
		L.append(f'\n## 종합 (§4)\n\nR1: ' + ', '.join(f'{SHORT[c]} {v}' for c, v in r1.items()) + f' → **{overall}**')
		gate_cells = [c for c in CELLS if r1[c] == '통과' and 'R3a_verdict' in S[c]]
		if gate_cells:
			ok = all(S[c]['R3a_verdict'] == '통과' and S[c]['R3b_verdict'] == '만족' for c in gate_cells)
			S['gate_overall'] = '보존 장치가 선다' if ok else '보존 장치가 서지 않는다'
			L.append(f'\n게이트 (R1이 통과한 조건): **{S["gate_overall"]}**')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['check', 'retrain', 'gate', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--arm', choices=['RKF', 'RKT'], default='RKF')
	ap.add_argument('--steps', type=int, default=STEPS)
	ap.add_argument('--seed_steps', type=int, default=SEED_STEPS)
	ap.add_argument('--eval_freq', type=int, default=EVAL_FREQ)
	ap.add_argument('--curve_eps', type=int, default=CURVE_EPS)
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS)
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d21_root', default=D21)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	globals()['cmd_' + a.cmd](a)
