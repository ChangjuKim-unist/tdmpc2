"""Design 31 (research/docs/design31_torque_limit_ko.md): identify + retrain + guard under a torque limit (quadruped-run).

The condition 'tlim_<kappa>' clips every actuator force at kappa * F_ref (F_ref: a nominal reference force per actuator class,
measured once in stage 0). The actuator model is the torque-limit model of the method specification, fitted through the frozen
encoder and dynamics: a servo with force clip(gain * (act - l), +-gain * c) equals the nominal servo with the filter state
rewritten to l + clip(act - l, +-c) and the command rewritten to ctrl where the clip is inactive and to l +- c + tau * dl/dt
where it is active; c_i = kappa_i * c_ref_i, one kappa_i per actuator. Everything else is design 28's pipeline (imported):

  calib                                 stage 0: reference forces (nominal runs), ladder of kappa for the un-adapted planner,
                                        choice of the test level, code check of the transform at that level (no verdict)
  adapt    --cell C --seed S            10 real episodes, current method (BASE), kappa fit, admission test, PRE / BASE evaluated
  retrain  --cell C --seed S            retraining in the simulator with the fitted kappa (only if admitted), evaluated alone
  simcheck --cell C --seed S            the retrained and the pretrained agent in the identified simulator (kept only if better)
  gate     --cell C --seed S            design 27's gate, current method <-> retrained agent
  probe    --cell C                     false-admission probe: the torque-limit fit on design 28's stored data of cell C
  xeval    --src K1|DR --seed S         report: design 29's k = 1 control / design 30's randomized agent alone under the limit
  summarize                             registered verdicts F1-F5 and the report tables
Smoke tests must pass --out_root (another folder) and may shorten with --steps / --seed_steps / --eval_freq / --eval_eps / ...
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

import d28
from d01 import cell_parts, domain_of, dump
from d07 import fresh, interval, verdict
from d20 import run_set, summ
from d21 import Windows, window_error
from d26 import FIT_STEPS, K_LR, NQ, NU, quad_layout, str_loss, str_window_error
from d27 import PHYS, QUAL, Shifter27, epm, fmt
from d01 import make, phys_of
from d16 import DelayEnv

OUT, D28, D29, D30 = '/mnt/newssd/cjkim/td/d31', '/mnt/newssd/cjkim/td/d28', '/mnt/newssd/cjkim/td/d29', '/mnt/newssd/cjkim/td/d30'
HERE = os.path.dirname(os.path.abspath(__file__))
CAL_F = os.path.join(HERE, '../results/d31/calib.json')
TASK = 'quadruped-run'
SEEDS = list(range(49, 65))
LADDER, TARGET = [0.6, 0.5, 0.4, 0.3, 0.2], 500.0
GRID = [round(0.05 * i, 2) for i in range(2, 21)] + [1.25, 1.5, 2.0, 3.0]    # global start of the fit: 0.10 ... 1.00, then no limit
KAP_LO, KAP_HI = 0.02, 3.0
THETA, MARGIN, V0, MIN_ADMIT = d28.THETA, -25.0, 0.9, 14
R_EPS, EVAL_EPS, NOM_EPS, FT_STEPS, SIM_EPS = 5, 20, 5, 2000, 5
STEPS, SEED_STEPS, EVAL_FREQ, CURVE_EPS = 100_000, 5_000, 20_000, 5
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응 + 합의)', 'M': '방법 (입장 + 재학습 + 자기 시뮬레이터 검사 + 게이트)',
		'M0': '방법, 자기 시뮬레이터 검사 없이', 'RKF': '식별 재학습 (단독)', 'K1': 'k = 1 대조 (단독, 설계 29)', 'DR': '강성 무작위화 (단독, 설계 30, 10만 스텝)'}
CAL = {}


def cal():
	if not CAL:
		CAL.update(json.load(open(CAL_F)))
	return CAL


def kapvec(k):
	return 'kapvec:' + ','.join('%.6f' % float(v) for v in k)


class Shifter31(Shifter27):
	"""Shifter27 plus 'tlim_<kappa>' and 'kapvec:k1,...,k12': actuator i's force clipped at kappa_i * F_ref_i."""

	def set(self, cond):
		m = self.p.model
		m.actuator_forcelimited[:] = 0
		m.actuator_forcerange[:] = 0
		kap = None
		if isinstance(cond, str) and cond.startswith('tlim_'):
			kap = np.full(NU, float(cond[5:]))
		elif isinstance(cond, str) and cond.startswith('kapvec:'):
			kap = np.array([float(v) for v in cond[7:].split(',')])
		if kap is None:
			return super().set(cond)
		super().set('nominal')
		f = kap * self.o['gain'] * np.asarray(cal()['cref'])
		m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1] = -f, f
		m.actuator_forcelimited[:] = 1


def make31(task, compile_=False, seed=1):
	cfg, env, agent = make(task, compile_=compile_, seed=seed)
	env = DelayEnv(env)
	return cfg, env, agent, Shifter31(phys_of(env), task, env)


class TorqueTransform(torch.nn.Module):
	"""Torque-limit model on observations (filter state) and commands; the interface of d26.Transform (k holds kappa)."""

	def __init__(self, lay, tau, k):
		super().__init__()
		f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device='cuda')
		self.M, self.mid, self.half, self.tau = f(lay['M']), f(lay['mid']), f(lay['half']), float(tau)
		self.cref = f(cal()['cref'])
		self.k = torch.nn.Parameter(f(k).clone())

	def kk(self):
		return self.k.clamp(KAP_LO, KAP_HI)

	def c(self):
		return self.kk() * self.cref

	def _d(self, o):
		length = o[..., :NQ] @ self.M.T
		return length, o[..., 2 * NQ:2 * NQ + NU] - length

	def obs(self, o):
		c = self.c()
		length, d = self._d(o)
		act = length + torch.maximum(torch.minimum(d, c), -c)
		return torch.cat([o[..., :2 * NQ], act, o[..., 2 * NQ + NU:]], -1)

	def s(self, o):
		"""[act - l, l + tau_e * dl/dt] in command units (not normalised)."""
		length, d = self._d(o)
		return torch.cat([d, length + self.tau * (o[..., NQ:2 * NQ] @ self.M.T)], -1)

	def e(self, a, s):
		c = self.c()
		d, base = s[..., :NU], s[..., NU:]
		ctrl = self.mid + self.half * a
		e = torch.where(d.abs() < c, ctrl, base + torch.sign(d) * c)
		return ((e - self.mid) / self.half).clamp(-1, 1)


def fit_kappa(cfg, m, dyn0, lay, tau, data, seed, steps):
	"""One global kappa from a grid (the clip has no gradient where it is inactive), then per-actuator kappa by Adam (as d26.fit_k)."""
	torch.manual_seed(seed)
	grid = []
	with torch.no_grad():
		for g in GRID:
			tf = TorqueTransform(lay, tau, np.full(NU, g, np.float32))
			grid.append(str_window_error(m, dyn0, tf, cfg, data['obs'], data['act'])['all'])
	g0 = GRID[int(np.argmin(grid))]
	win = Windows(data)
	tf = TorqueTransform(lay, tau, np.full(NU, g0, np.float32))
	opt = torch.optim.Adam([tf.k], lr=K_LR)
	log = [dict(grid=dict(zip(map(str, GRID), grid)), start=g0)]
	for step in range(1, steps + 1):
		obs, act, _ = win.sample(cfg.batch_size, cfg.horizon)
		loss = str_loss(m, dyn0, tf, obs, act, cfg)
		loss.backward()
		opt.step()
		opt.zero_grad(set_to_none=True)
		if step % 100 == 0:
			log.append(dict(step=step, loss=float(loss), k=[round(float(v), 3) for v in tf.kk()]))
	tf.k.requires_grad_(False)
	tf.k.copy_(tf.kk())
	return tf, log


# design 28's pipeline with the torque-limit family in place of the stiffness family
d28.make27, d28.fit_k, d28.Transform, d28.kvec = make31, fit_kappa, TorqueTransform, kapvec


def frozen(agent0):
	for p in agent0.model.parameters():
		p.requires_grad_(False)
	return copy.deepcopy(agent0.model._dynamics).eval()


def ratio_of(cfg, m, dyn0, tf, obs, act):
	with torch.no_grad():
		es = str_window_error(m, dyn0, tf, cfg, obs, act)['all']
		en = window_error(m, dyn0, None, cfg, obs, act)['all']
	return es, en, es / en


# ----------------------------------------------------------------------------- stage 0

def cmd_calib(a):
	global CAL_F
	tau = json.load(open(PHYS))['tau']
	cfg, env, agent0, sh = make31(TASK)
	domain, lay = domain_of(TASK), quad_layout(env)
	dyn0 = frozen(agent0)
	M = np.asarray(lay['M'])
	gap = lambda obs: np.abs(obs[..., 2 * NQ:2 * NQ + NU] - obs[..., :NQ] @ M.T).reshape(-1, NU)
	out, runs = dict(tau=tau, ladder={}), {}

	def run(cond):
		eps, ds = [], []
		for s in (1, 2):
			e, d = run_set(agent0, env, sh, domain, cond, a.screen_eps, True, 5000 + s)
			eps += e
			ds.append(d)
		return eps, {k: np.concatenate([d[k] for d in ds], 0) for k in ('obs', 'act')}

	eps, d = run('nominal')
	p99 = np.percentile(gap(d['obs']), 99, axis=0)
	cref = np.array([p99[i % 3::3].mean() for i in range(NU)])            # one value per actuator class (yaw, lift, extend)
	out.update(nominal=summ(eps), p99=[float(v) for v in p99], cref=[float(v) for v in cref],
			   fref=[float(v) for v in cref * sh.o['gain']])
	CAL.update(cref=out['cref'])
	print('nominal', round(out['nominal']['ret'], 1), 'c_ref (yaw, lift, extend)', [round(float(v), 4) for v in cref[:3]], flush=True)
	for kap in LADDER:
		eps, d = run(f'tlim_{kap:g}')
		runs[kap] = d
		sat = float((gap(d['obs']) >= kap * cref).mean())
		out['ladder'][f'{kap:g}'] = dict(summary=summ(eps), saturated=sat)
		print('tlim', kap, {k: round(v, 2) for k, v in out['ladder'][f'{kap:g}']['summary'].items()}, 'saturated', round(sat, 3), flush=True)
	rets = [out['ladder'][f'{kap:g}']['summary']['ret'] for kap in LADDER]
	kap = LADDER[int(np.argmin(np.abs(np.array(rets) - TARGET)))]
	out['kappa'] = kap
	# code check (no verdict): the transform with the true kappa and a fit, on the ladder's own runs at the chosen level
	d = runs[kap]
	tf = TorqueTransform(lay, tau, np.full(NU, kap, np.float32))
	es, en, r = ratio_of(cfg, agent0.model, dyn0, tf, d['obs'], d['act'])
	tff, log = fit_kappa(cfg, agent0.model, dyn0, lay, tau, d, 0, a.fit_steps)
	esf, _, rf = ratio_of(cfg, agent0.model, dyn0, tff, d['obs'], d['act'])
	out['check'] = dict(err_true=es, err_raw=en, ratio_true=r, khat=[float(v) for v in tff.kk()], ratio_fit=rf, start=log[0]['start'])
	print('chosen kappa', kap, '| ratio at the true kappa', round(r, 3), '| fitted', [round(float(v), 2) for v in tff.kk()], 'ratio', round(rf, 3), flush=True)
	os.makedirs(a.out_root, exist_ok=True)
	dump(f'{a.out_root}/calib.json', out)


# ----------------------------------------------------------------------------- stages 1-2 (design 28's commands) and the in-simulator check

def cmd_adapt(a):
	d28.cmd_adapt(a)


def cmd_retrain(a):
	a.arm = 'RKF'
	d28.cmd_retrain(a)


def cmd_gate(a):
	d28.cmd_gate(a)


def cmd_simcheck(a):
	s, root = a.seed, f'{a.out_root}/{a.cell}/s{a.seed:02d}'
	if os.path.exists(f'{root}/simcheck.json') or not os.path.exists(f'{root}/RKF/final.pt'):
		print(a.cell, s, 'exists or no retrained agent, skip', flush=True)
		return
	ad = json.load(open(f'{root}/done.json'))
	cfg, env, agent0, sh = make31(TASK)
	domain = domain_of(TASK)
	rk = fresh(cfg)
	rk.load(f'{root}/RKF/final.pt')
	res = dict(cell=a.cell, seed=s, k=ad['k'])
	for name, actor in (('PRE', agent0), ('RKF', rk)):
		eps, _ = run_set(actor, env, sh, domain, kapvec(ad['k']), a.sim_eps, True, 6000 + s)
		res[name] = dict(summary=summ(eps), episodes=eps)
		print('simcheck', a.cell, s, name, round(res[name]['summary']['ret'], 1), flush=True)
	res['keep'] = bool(res['RKF']['summary']['ret'] > res['PRE']['summary']['ret'])
	dump(f'{root}/simcheck.json', res)


def cmd_probe(a):
	"""The torque-limit fit and its admission ratio on design 28's stored data (same 8 / 2 split), one file per cell."""
	out = f'{a.out_root}/probe/{a.cell}.json'
	if os.path.exists(out):
		print('exists, skip', out, flush=True)
		return
	tau = json.load(open(PHYS))['tau']
	cfg, env, agent0, sh = make31(TASK)
	lay, dyn0, res = quad_layout(env), frozen(agent0), {}
	for s in a.seeds:
		f = f'{a.d28_root}/{a.cell}/s{s:02d}/data.npz'
		if not os.path.exists(f):
			continue
		z = np.load(f)
		data = {k: z[k] for k in ('obs', 'act')}
		E = data['obs'].shape[0]
		held = [a.r_eps - 1, E - 1]
		train = [e for e in range(E) if e not in held]
		tf8, log = fit_kappa(cfg, agent0.model, dyn0, lay, tau, {k: data[k][train] for k in data}, s, a.fit_steps)
		es, en, r = ratio_of(cfg, agent0.model, dyn0, tf8, data['obs'][held], data['act'][held])
		ad = json.load(open(f'{a.d28_root}/{a.cell}/s{s:02d}/done.json'))
		res[str(s)] = dict(k8=[float(v) for v in tf8.kk()], start=log[0]['start'], ratio=r, admitted=bool(r < THETA), stiff_ratio=ad['ratio'])
		print('probe', a.cell, s, 'torque ratio', round(r, 3), 'stiffness ratio (design 28)', round(ad['ratio'], 3), 'start', log[0]['start'], flush=True)
	os.makedirs(os.path.dirname(out), exist_ok=True)
	dump(out, res)


def cmd_xeval(a):
	s = a.seed
	ck = f'{a.d29_root}/K1/s{s:02d}/final.pt' if a.src == 'K1' else f'{a.d30_root}/DR/s{s:02d}/ck_100000.pt'
	out = f'{a.out_root}/xeval/{a.cell}/{a.src}_s{s:02d}.json'
	if os.path.exists(out) or not os.path.exists(ck):
		print('exists or no checkpoint, skip', out, ck, flush=True)
		return
	cfg, env, agent0, sh = make31(TASK)
	domain, cond = domain_of(TASK), cell_parts(a.cell)[1]
	ag = fresh(cfg)
	ag.load(ck)
	eps, _ = run_set(ag, env, sh, domain, cond, a.eval_eps, True, 3000 + s)
	os.makedirs(os.path.dirname(out), exist_ok=True)
	dump(out, dict(src=a.src, seed=s, summary=summ(eps), episodes=eps))
	print('xeval', a.src, s, {k_: round(v, 2) for k_, v in summ(eps).items()}, flush=True)


# ----------------------------------------------------------------------------- summary

def cmd_summarize(a):
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	c0 = ld(f'{a.out_root}/calib.json') or cal()
	L = ['# 설계 31 결과 요약 (자동 생성, `d31.py summarize`)\n', '구간은 seed 단위 짝 차이의 t 구간 97.5 %다.\n']
	S = {}
	if 'ladder' in c0:
		L.append('## 0단계: 기준 힘과 조건 수준 (판정 없음)\n')
		L.append(f'평소 조건 return {c0["nominal"]["ret"]:.0f}. 기준 힘(평소 주행에서 힘 크기의 99번째 백분위, yaw / lift / extend): ' +
				 ' / '.join(f'{v:.0f}' for v in c0['fref'][:3]) + '\n')
		L.append('| 토크 상한 배율 | 적응 없음 return | 넘어짐 횟수 | 상한에 걸린 시간 비율 |')
		L.append('|---|---|---|---|')
		for kap, v in c0['ladder'].items():
			L.append(f'| {kap} | {v["summary"]["ret"]:.0f} | {v["summary"]["falls"]:.1f} | {v["saturated"]:.2f} |')
		ch = c0['check']
		L.append(f'\n고른 배율: **{c0["kappa"]:g}** (적응 없음 return이 {TARGET:.0f}에 가장 가까운 값). 코드 확인: 참값 배율의 변환이 사전학습 모델의 3스텝 latent 오차를 '
				 f'{ch["ratio_true"]:.2f}배로 만든다. 같은 자료에 맞춘 배율은 {min(ch["khat"]):.2f}–{max(ch["khat"]):.2f}(오차 {ch["ratio_fit"]:.2f}배).')
	cell = a.cell
	A = {s: ld(f'{a.out_root}/{cell}/s{s:02d}/done.json') for s in a.seeds}
	seeds = [s for s in a.seeds if A[s]]
	if len(seeds) >= 2:
		R = S['main'] = dict(cell=cell, seeds=seeds)
		true = float(cell.split('_')[-1])
		rk = {s: ld(f'{a.out_root}/{cell}/s{s:02d}/RKF/done.json') for s in seeds}
		g = {s: ld(f'{a.out_root}/{cell}/s{s:02d}/G/done.json') for s in seeds}
		sc = {s: ld(f'{a.out_root}/{cell}/s{s:02d}/simcheck.json') for s in seeds}
		adm = [s for s in seeds if A[s]['admitted']]
		pending = [s for s in adm if not (g[s] and sc[s])]
		keep = [s for s in adm if sc[s] and sc[s]['keep']]
		ks = np.array([A[s]['k'] for s in seeds])
		R.update(admitted=adm, pending=pending, keep=keep, ratio=[A[s]['ratio'] for s in seeds], k_mean=ks.mean(0).tolist())
		L.append(f'\n## 토크 상한 {true:g}배 (seed {len(seeds)}개)\n')
		L.append(f'입장: {len(adm)}/{len(seeds)}개 seed (오차 비 {min(R["ratio"]):.2f}–{max(R["ratio"]):.2f}, 문턱 {THETA}). '
				 f'맞춘 배율(참값 {true:g}): actuator 종류별 seed 평균 yaw {ks[:, 0::3].mean():.2f}, lift {ks[:, 1::3].mean():.2f}, extend {ks[:, 2::3].mean():.2f}; '
				 f'전체 범위 {ks.min():.2f}–{ks.max():.2f}. 자기 시뮬레이터 검사 통과: {len(keep)}/{len(adm)}.')
		if pending:
			L.append(f'\n**아직 끝나지 않은 seed: {pending}. 아래 판정은 이 seed가 끝나야 확정된다.**')
		done = [s for s in seeds if s not in pending]
		E = {'PRE': {s: A[s]['PRE'] for s in done}, 'BASE': {s: A[s]['BASE'] for s in done},
			 'M': {s: (g[s] if s in keep else A[s]['BASE']) for s in done}, 'M0': {s: (g[s] if s in adm else A[s]['BASE']) for s in done}}
		ret = lambda arm, c='shift', ss=None: np.array([epm(E[arm][s][c]['episodes']) for s in (ss or done)])
		if len(done) >= 2:
			pre_nom = float(ret('PRE', 'nominal').mean())
			L.append('\n| 팔 | 바뀐 조건 return | 넘어짐 횟수 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
			L.append('|---|---|---|---|---|')
			R['arms'] = {}
			for arm in ('PRE', 'BASE', 'M', 'M0'):
				q = lambda k_: float(np.mean([epm(E[arm][s]['shift']['episodes'], k_) for s in done]))
				nom = float(ret(arm, 'nominal').mean())
				R['arms'][arm] = dict(ret=q('ret'), nominal=nom, nominal_ratio=nom / pre_nom, **{k_: q(k_) for k_ in QUAL})
				L.append(f'| {NAME[arm]} | {q("ret"):.0f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | '
						 f'{q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | {nom:.0f} ({nom / pre_nom:.2f}) |')
			f2, f3 = interval(ret('M') - ret('BASE')), interval(ret('M') - ret('PRE'))
			v = dict(F1='통과' if len(adm) >= MIN_ADMIT else '실패', F2=verdict(f2, 0.0), F3=verdict(f3, MARGIN),
					 F4='통과' if R['arms']['M']['nominal_ratio'] >= V0 else '실패')
			R.update(F2=f2, F3=f3, verdicts=v)
			L.append('\n| 판정 | 값 | 결과 |')
			L.append('|---|---|---|')
			L.append(f'| F1 입장 ({MIN_ADMIT}개 이상) | {len(adm)}/{len(seeds)} | {v["F1"]} |')
			L.append(f'| F2 이득: 방법 − 지금 방법 (아래 끝 > 0) | {fmt(f2)} | {v["F2"]} |')
			L.append(f'| F3 해 없음: 방법 − 적응 없음 (아래 끝 > {MARGIN:g}) | {fmt(f3)} | {v["F3"]} |')
			L.append(f'| F4 보존: 평소 조건 비율 ({V0} 이상) | {R["arms"]["M"]["nominal_ratio"]:.2f} | {v["F4"]} |')
			L.append('\n| 보고 (판정 없음) | seed 수 | seed 단위 평균 [t 구간 97.5 %] |')
			L.append('|---|---|---|')
			R['report'] = {}

			def rep(label, x, n):
				if n >= 2:
					R['report'][label] = interval(x)
					L.append(f'| {label} | {n} | {fmt(R["report"][label])} |')

			rep('지금 방법 − 적응 없음', ret('BASE') - ret('PRE'), len(done))
			rep('방법(검사 없이) − 지금 방법', ret('M0') - ret('BASE'), len(done))
			ar = [s for s in done if s in adm and rk[s]]
			if len(ar) >= 2:
				rkr = np.array([epm(rk[s]['shift']['episodes']) for s in ar])
				rkn = np.array([epm(rk[s]['nominal']['episodes']) for s in ar])
				gon = [g[s]['shift']['gate_mean']['on'] for s in ar]
				gnm = [g[s]['nominal']['gate_mean']['on'] for s in ar]
				rep('식별 재학습 단독 − 지금 방법 (입장한 seed)', rkr - ret('BASE', ss=ar), len(ar))
				L.append(f'| 식별 재학습 단독의 return (입장한 seed) | {len(ar)} | 바뀐 조건 {rkr.mean():.0f}, 평소 조건 {rkn.mean():.0f} ({rkn.mean() / pre_nom:.2f}) |')
				L.append(f'| 게이트가 켜진 비율 (입장한 seed) | {len(ar)} | 바뀐 조건 {np.mean(gon):.2f}, 평소 조건 {np.mean(gnm):.2f} |')
				for src in ('K1', 'DR'):
					X = {s: ld(f'{a.out_root}/xeval/{cell}/{src}_s{s:02d}.json') for s in ar}
					xs = [s for s in ar if X[s]]
					if len(xs) >= 2:
						xr = np.array([epm(X[s]['episodes']) for s in xs])
						rr = np.array([epm(rk[s]['shift']['episodes']) for s in xs])
						rep(f'식별 재학습 단독 − {NAME[src]}', rr - xr, len(xs))
						rep(f'{NAME[src]} − 지금 방법', xr - ret('BASE', ss=xs), len(xs))
						L.append(f'| {NAME[src]}의 return | {len(xs)} | {xr.mean():.0f} |')
				scs = [s for s in ar if sc[s]]
				if scs:
					L.append(f'| 자기 시뮬레이터 안 return (5 에피소드) | {len(scs)} | 사전학습 {np.mean([sc[s]["PRE"]["summary"]["ret"] for s in scs]):.0f}, '
							 f'재학습 {np.mean([sc[s]["RKF"]["summary"]["ret"] for s in scs]):.0f}; 통과 못 한 seed {[s for s in scs if not sc[s]["keep"]] or "없음"} |')
				L.append('\nseed별 바뀐 조건 return: ' + '; '.join(f'{NAME[arm]} ' + ', '.join(f'{x:.0f}' for x in ret(arm)) for arm in ('PRE', 'BASE', 'M')) +
						 '; 식별 재학습 단독(입장한 seed) ' + ', '.join(f'{x:.0f}' for x in rkr))
	P = {c: ld(f'{a.out_root}/probe/{TASK}__{c}.json') for c in a.probe_cells}
	if any(P.values()):
		L.append('\n## 다른 조건의 자료에 토크 상한 모델을 맞췄을 때 (설계 28의 저장 자료, 같은 입장 시험)\n')
		L.append('| 조건 | seed 수 | 토크 상한 모델의 오차 비 | 입장한 seed 수 | 강성 모델의 오차 비 (설계 28) |')
		L.append('|---|---|---|---|---|')
		S['probe'] = {}
		for c, v in P.items():
			if not v:
				continue
			r, sr = [x['ratio'] for x in v.values()], [x['stiff_ratio'] for x in v.values()]
			n = sum(x['admitted'] for x in v.values())
			S['probe'][c] = dict(n=len(v), admitted=n, ratio=[min(r), max(r)], stiff_ratio=[min(sr), max(sr)])
			L.append(f'| {c} | {len(v)} | {min(r):.2f}–{max(r):.2f} | {n} | {min(sr):.2f}–{max(sr):.2f} |')
		if 'nominal' in S['probe'] and 'main' in S and 'verdicts' in S['main']:
			S['main']['verdicts']['F5'] = '통과' if S['probe']['nominal']['admitted'] == 0 and S['probe']['nominal']['n'] >= 2 else '실패'
			L.append(f'\nF5 거짓 입장 없음 (변화 없음 자료에서 입장 0개): **{S["main"]["verdicts"]["F5"]}**')
	if 'main' in S and 'verdicts' in S['main']:
		v = S['main']['verdicts']
		if len(v) == 5 and not S['main']['pending']:
			if all(x == '통과' for x in v.values()):
				S['overall'] = '토크 상한에서 IRG가 선다'
			elif v['F1'] == '실패' or v['F2'] == '실패' or v['F3'] == '실패':
				S['overall'] = '토크 상한에서 IRG가 서지 않는다'
			else:
				S['overall'] = '미결'
			L.append('\n## 종합 (§5)\n\n' + ', '.join(f'{k} {x}' for k, x in v.items()) + f'\n\n→ **{S["overall"]}**')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['calib', 'adapt', 'retrain', 'simcheck', 'gate', 'probe', 'xeval', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--seeds', type=int, nargs='*', default=SEEDS)
	ap.add_argument('--src', choices=['K1', 'DR'], default='K1')
	ap.add_argument('--arm', default='RKF')
	ap.add_argument('--r_eps', type=int, default=R_EPS)
	ap.add_argument('--ft_steps', type=int, default=FT_STEPS)
	ap.add_argument('--fit_steps', type=int, default=FIT_STEPS)
	ap.add_argument('--steps', type=int, default=STEPS)
	ap.add_argument('--seed_steps', type=int, default=SEED_STEPS)
	ap.add_argument('--eval_freq', type=int, default=EVAL_FREQ)
	ap.add_argument('--curve_eps', type=int, default=CURVE_EPS)
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS)
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS)
	ap.add_argument('--sim_eps', type=int, default=SIM_EPS)
	ap.add_argument('--screen_eps', type=int, default=5)
	ap.add_argument('--probe_cells', nargs='*', default=['nominal', 'leg_0', 'motor_0.35', 'friction_0.15'])
	ap.add_argument('--calib', default=CAL_F)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d28_root', default=D28)
	ap.add_argument('--d29_root', default=D29)
	ap.add_argument('--d30_root', default=D30)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	CAL_F = a.calib
	globals()['cmd_' + a.cmd](a)
