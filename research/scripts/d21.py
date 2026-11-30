"""Design 21 (research/docs/design21_nested_structured_adaptation_ko.md): nested adaptation of the model class, from a structured
actuation hypothesis to the free-form latent dynamics, on the same 10 real episodes; deployment is the consensus planner as before.

One process = one (cell, seed). Data are collected exactly as design 20's control arm (un-adapted planner, exploration noise on):
  round 1   5 episodes (seed 1000 + s), round 2   5 episodes (seed 2000 + s)
Model classes fitted on the 10 episodes (torch seed s), reward / Q / policy / encoder pretrained and frozen in all of them:
  BASE  the current method: design 02 sim-mix fine-tuning of the latent dynamics from the pretrained checkpoint (d07.finetune_mix)
  A     actuation adapter in front of the FROZEN pretrained dynamics:  e_t = clip(alpha * a_t + beta * a_{t-1} + bias, -1, 1),
        z' = d_s(z, e_t);  3 * action_dim parameters (init alpha 1, beta 0, bias 0), real data only
  AB    A's adapter (frozen) in front of the dynamics, then BASE's sim-mix fine-tuning of the dynamics from the pretrained checkpoint;
        the real half goes through the adapter, the simulation half does not
  SEL   class chosen by the held-out loss: the three classes are refitted on 8 episodes (the last episode of each round held out) and
        the class with the lowest official consistency loss on the 2 held-out episodes is taken; SEL's result is that class's result
Deployment: consensus (design 06 min rule) between the simulation member (d_s, raw actions) and the adapted member. With an adapter the
adapted member feeds the effective action e_t to the dynamics, the reward head and the terminal Q; a_{t-1} of the first planned step is
the action decided at the previous control step (zero at the start of an episode).
  eval      20 shifted + 5 nominal episodes (seed 3000 + s), no exploration noise; PRE = un-adapted planner on the same seeds
  error     each class's consistency loss on the pooled evaluation episodes of this seed, over all windows and fallen-start windows

Commands:  run --cell C --seed S   |   summarize
Smoke tests must pass --out_root (another folder) and may shorten with --r_eps / --eval_eps / --nom_eps / --ft_steps.
The official TD-MPC2 code is imported, not modified.
"""
import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import math as tdmath

from d01 import cell_parts, domain_of, dump
from d02 import N_SIM, load_sim
from d06 import ConAgent, consensus, plan_value
from d07 import finetune_mix, fresh, interval, verdict
from d16 import make16
from d20 import SHORT as SHORT20, denom as denom20, run_set, summ

OUT = '/mnt/newssd/cjkim/td/d21'
CELLS = ['quadruped-run__leg_0', 'walker-run__delay_1', 'quadruped-run__motor_0.35', 'walker-run__friction_0.15',
		 'walker-run__mass_1.5']                                         # mass: added before any main-run result (§2.1), outside the adapter's family
SHORT = dict(SHORT20, **{'walker-run__mass_1.5': 'walker 몸통 질량 1.5배'})
MAIN = 'quadruped-run__leg_0'
IN_FAMILY = {'quadruped-run__leg_0': True, 'walker-run__delay_1': True, 'quadruped-run__motor_0.35': True, 'walker-run__friction_0.15': False,
			 'walker-run__mass_1.5': False}
ALT = {'REAL2k': (False, 2000), 'MIX10k': (True, 10_000), 'REAL10k': (False, 10_000)}   # §4.1: alternative explanations of design 20


def denom(cell, s):
	try:
		return denom20(cell, s)
	except KeyError:
		return None
CLASSES = ['BASE', 'A', 'AB']
ARMS = CLASSES + ['SEL']
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응)', 'A': '행동 통로 모듈만', 'AB': '행동 통로 모듈 + latent dynamics 적응', 'SEL': '떼어 둔 데이터로 고른 것'}
R_EPS, EVAL_EPS, NOM_EPS, FT_STEPS = 5, 20, 5, 2000
ADP_LR = 1e-2
MARGIN, V0_RATIO = -25.0, 0.9


# ----------------------------------------------------------------------------- model classes

class Adapter(torch.nn.Module):
	"""Effective action of the actuation hypothesis: gain, one-step memory and offset per action dimension."""

	def __init__(self, action_dim):
		super().__init__()
		self.alpha = torch.nn.Parameter(torch.ones(action_dim))
		self.beta = torch.nn.Parameter(torch.zeros(action_dim))
		self.bias = torch.nn.Parameter(torch.zeros(action_dim))

	def forward(self, a, prev):
		return (self.alpha * a + self.beta * prev + self.bias).clamp(-1, 1)

	def values(self):
		return {k: [float(v) for v in getattr(self, k).detach().cpu()] for k in ('alpha', 'beta', 'bias')}


def eff(adp, a, prev):
	return a if adp is None else adp(a, prev)


class Windows:
	"""Uniform windows of H transitions with the action that preceded the window (zero at the start of an episode)."""

	def __init__(self, data, eps=None):
		obs, act = np.asarray(data['obs'], np.float32), np.asarray(data['act'], np.float32)
		if eps is not None:
			obs, act = obs[list(eps)], act[list(eps)]
		self.obs, self.act = torch.as_tensor(obs, device='cuda'), torch.as_tensor(act, device='cuda')
		self.E, self.T = self.act.shape[:2]

	def sample(self, B, H):
		e = torch.randint(0, self.E, (B,), device='cuda')
		i = torch.randint(0, self.T - H + 1, (B,), device='cuda')
		obs = torch.stack([self.obs[e, i + h] for h in range(H + 1)])
		act = torch.stack([self.act[e, i + h] for h in range(H)])
		prev = self.act[e, (i - 1).clamp(min=0)] * (i > 0).float().unsqueeze(-1)
		return obs, act, prev


def rollout_loss(m, dyn, adp, obs, act, prev, cfg):
	"""Official consistency loss (d02.consistency) with the effective action of the adapter fed to the dynamics."""
	with torch.no_grad():
		zs = m.encode(obs, None)
	z, loss = zs[0], 0
	for t in range(cfg.horizon):
		z = dyn(torch.cat([z, eff(adp, act[t], prev)], dim=-1))
		loss = loss + F.mse_loss(z, zs[t + 1]) * cfg.rho ** t
		prev = act[t]
	return loss / cfg.horizon


def fit_adapter(cfg, m, dyn0, data, seed, steps, eps=None):
	"""Class A: the adapter alone, real data only, pretrained dynamics frozen."""
	torch.manual_seed(seed)
	win = Windows(data, eps)
	adp = Adapter(cfg.action_dim).cuda()
	opt = torch.optim.Adam(adp.parameters(), lr=ADP_LR)
	log = []
	for step in range(1, steps + 1):
		obs, act, prev = win.sample(cfg.batch_size, cfg.horizon)
		loss = rollout_loss(m, dyn0, adp, obs, act, prev, cfg)
		loss.backward()
		opt.step()
		opt.zero_grad(set_to_none=True)
		if step % 100 == 0:
			log.append(dict(step=step, consistency=float(loss)))
	for p in adp.parameters():
		p.requires_grad_(False)
	return adp, log


def fit_residual(cfg, data, sim, adp, seed, steps, eps=None):
	"""Class AB: BASE's sim-mix fine-tuning of the dynamics from the pretrained checkpoint, the real half through the frozen adapter."""
	agent = fresh(cfg)
	torch.manual_seed(seed)
	win, swin = Windows(data, eps), Windows(sim, range(N_SIM))
	m = agent.model
	params = list(m._dynamics.parameters())
	opt = torch.optim.Adam(params, lr=cfg.lr)
	log = []
	for step in range(1, steps + 1):
		obs, act, prev = win.sample(cfg.batch_size, cfg.horizon)
		loss = rollout_loss(m, m._dynamics, adp, obs, act, prev, cfg)
		sobs, sact, sprev = swin.sample(cfg.batch_size, cfg.horizon)
		loss_s = rollout_loss(m, m._dynamics, None, sobs, sact, sprev, cfg)
		(0.5 * (loss + loss_s)).backward()
		torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
		opt.step()
		opt.zero_grad(set_to_none=True)
		if step % 100 == 0:
			log.append(dict(step=step, consistency=float(loss), sim=float(loss_s)))
	return agent, log


def fit_real(cfg, data, seed, steps):
	"""BASE without the simulation half (real data only), from the pretrained checkpoint; §4.1 alternative explanation."""
	agent = fresh(cfg)
	torch.manual_seed(seed)
	win = Windows(data)
	m = agent.model
	params = list(m._dynamics.parameters())
	opt = torch.optim.Adam(params, lr=cfg.lr)
	for step in range(1, steps + 1):
		obs, act, prev = win.sample(cfg.batch_size, cfg.horizon)
		loss = rollout_loss(m, m._dynamics, None, obs, act, prev, cfg)
		loss.backward()
		torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
		opt.step()
		opt.zero_grad(set_to_none=True)
	return agent


@torch.no_grad()
def window_error(m, dyn, adp, cfg, obs, act, start_mask=None):
	"""Consistency loss per window over all windows of the given episodes (and over the windows whose first state is fallen)."""
	H = cfg.horizon
	obs = torch.as_tensor(np.asarray(obs, np.float32), device='cuda')
	act = torch.as_tensor(np.asarray(act, np.float32), device='cuda')
	E, T = act.shape[:2]
	zs = m.encode(obs.reshape(E * (T + 1), -1), None).reshape(E, T + 1, -1)
	n = T - H + 1
	z = zs[:, :n].reshape(E * n, -1)
	prev = torch.cat([torch.zeros_like(act[:, :1]), act[:, :n - 1]], 1).reshape(E * n, -1)
	tot = torch.zeros(E * n, device='cuda')
	for h in range(H):
		a = act[:, h:h + n].reshape(E * n, -1)
		z = dyn(torch.cat([z, eff(adp, a, prev)], dim=-1))
		tot = tot + cfg.rho ** h * F.mse_loss(z, zs[:, h + 1:h + 1 + n].reshape(E * n, -1), reduction='none').mean(-1)
		prev = a
	tot = (tot / H).cpu().numpy()
	out = dict(all=float(tot.mean()))
	if start_mask is not None:
		mask = np.asarray(start_mask)[:, :n].reshape(-1)
		out.update(fallen=float(tot[mask].mean()) if mask.any() else float('nan'), n_fallen=int(mask.sum()))
	return out


# ----------------------------------------------------------------------------- deployment

class AdpCon:
	"""Consensus planner whose adapted member carries an actuation adapter (official agent._plan, _estimate_value replaced)."""

	def __init__(self, agent, dyn0, adp):
		self.agent, self.dyn0, self.adp = agent, dyn0, adp
		self.prev = None
		self.sim_binds = []
		agent._estimate_value = self._est

	@torch.no_grad()
	def _value(self, z, actions):
		cfg, m = self.agent.cfg, self.agent.model
		G, disc = 0, 1
		prev = self.prev.expand(z.shape[0], -1)
		for t in range(cfg.horizon):
			e = self.adp(actions[t], prev)
			reward = tdmath.two_hot_inv(m.reward(z, e, None), cfg)
			z = m._dynamics(torch.cat([z, e], dim=-1))
			G = G + disc * reward
			disc = disc * self.agent.discount
			prev = actions[t]
		action, _ = m.pi(z, None)
		return G + disc * m.Q(z, self.adp(action, prev), None, return_type='avg')

	@torch.no_grad()
	def _est(self, z, actions, task):
		jx = self._value(z, actions).nan_to_num(0)
		js = plan_value(self.agent, z, actions, self.dyn0).nan_to_num(0)
		value, a_s, a_x = consensus(js, jx)
		return value

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False):
		if t0 or self.prev is None:
			self.prev = torch.zeros(1, self.agent.cfg.action_dim, device='cuda')
		a = self.agent.act(obs, t0=t0, eval_mode=eval_mode)
		self.prev = a.to('cuda').reshape(1, -1).float()
		return a


# ----------------------------------------------------------------------------- run

def cmd_run(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/{a.cell}/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	cfg, env, agent0, sh = make16(task)
	domain = domain_of(task)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	for p in dyn0.parameters():
		p.requires_grad_(False)
	sim = load_sim(task)
	res, t_all = dict(cell=a.cell, seed=s, args=vars(a)), time.time()
	keep = ('obs', 'act', 'rew')

	eps1, d1 = run_set(agent0, env, sh, domain, cond, a.r_eps, False, 1000 + s)
	eps2, d2 = run_set(agent0, env, sh, domain, cond, a.r_eps, False, 2000 + s)
	data = {k: np.concatenate([d1[k], d2[k]], 0) for k in keep}
	np.savez_compressed(f'{folder}/data.npz', **{k: data[k].astype(np.float32) for k in keep},
						fallen=np.concatenate([d1['fallen'], d2['fallen']], 0))
	res['collect'] = dict(round1=summ(eps1), round2=summ(eps2))
	E = data['obs'].shape[0]
	held = [a.r_eps - 1, E - 1]                                            # last episode of each round
	train = [e for e in range(E) if e not in held]

	def fit(eps):
		"""The three classes on the given episodes (None = all): {class: (agent, adapter, log)}."""
		sub = data if eps is None else {k: data[k][eps] for k in keep}
		base, log_b = finetune_mix(cfg, sub, sim, s, a.ft_steps)
		adp, log_a = fit_adapter(cfg, agent0.model, dyn0, sub, s, a.ft_steps)
		ab, log_ab = fit_residual(cfg, sub, sim, adp, s, a.ft_steps)
		return {'BASE': (base, None, log_b), 'A': (fresh(cfg), adp, log_a), 'AB': (ab, adp, log_ab)}

	# selection: classes refitted on 8 episodes, scored on the 2 held-out episodes
	sel_fit = fit(train)
	hobs, hact = data['obs'][held], data['act'][held]
	res['held_out'] = {c: window_error(ag.model, ag.model._dynamics, adp, cfg, hobs, hact)['all'] for c, (ag, adp, _) in sel_fit.items()}
	res['held_out']['PRE'] = window_error(agent0.model, dyn0, None, cfg, hobs, hact)['all']
	res['selected'] = min(CLASSES, key=lambda c: res['held_out'][c])
	res['adapter_sel'] = sel_fit['A'][1].values()
	print(a.cell, s, 'held-out', {k: round(v, 5) for k, v in res['held_out'].items()}, 'selected', res['selected'], flush=True)
	del sel_fit

	# final models on all 10 episodes
	fin = fit(None)
	res['adapter'] = fin['A'][1].values()
	res['fit'] = {c: (fin[c][2][-1] if fin[c][2] else None) for c in CLASSES}
	torch.save(dict(adapter=fin['A'][1].state_dict(), BASE=fin['BASE'][0].model._dynamics.state_dict(), AB=fin['AB'][0].model._dynamics.state_dict()),
			   f'{folder}/models.pt')
	print(a.cell, s, 'adapter', {k: [round(x, 2) for x in v] for k, v in res['adapter'].items()}, flush=True)

	def evaluate(actor, tag):
		out, rec = {}, None
		for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
			t0 = time.time()
			eps, d = run_set(actor, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
			out[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t0)
			if c == 'shift':
				rec = d
				np.savez_compressed(f'{folder}/rec_{tag}.npz', obs=d['obs'].astype(np.float32), act=d['act'].astype(np.float32),
									rew=d['rew'].astype(np.float32), fallen=d['fallen'])
			print(a.cell, s, tag, c, {k: round(v, 2) for k, v in out[c]['summary'].items()}, f'{out[c]["seconds"]:.0f}s', flush=True)
		return out, rec

	recs = {}
	res['PRE'], recs['PRE'] = evaluate(agent0, 'PRE')
	for c in CLASSES:
		ag, adp, _ = fin[c]
		actor = ConAgent(ag, dyn0) if adp is None else AdpCon(ag, dyn0, adp)
		res[c], recs[c] = evaluate(actor, c)
		dump(f'{folder}/partial.json', res)

	# mechanism: model error on the pooled evaluation episodes of this seed (no model was trained on them)
	keys = ['PRE'] + CLASSES
	obs = np.concatenate([recs[k]['obs'] for k in keys], 0)
	act = np.concatenate([recs[k]['act'] for k in keys], 0)
	fl = np.concatenate([recs[k]['fallen'] for k in keys], 0)
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)
	res['error'] = {'PRE': window_error(agent0.model, dyn0, None, cfg, obs, act, start)}
	for c in CLASSES:
		ag, adp, _ = fin[c]
		res['error'][c] = window_error(ag.model, ag.model._dynamics, adp, cfg, obs, act, start)
	print(a.cell, s, 'error', {k: (round(v['all'], 5), round(v['fallen'], 5)) for k, v in res['error'].items()}, flush=True)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)
	print(a.cell, s, 'done', f'{res["seconds"]:.0f}s', flush=True)


def cmd_alt(a):
	"""§4.1 (registered before any main-run result): is design 20's flat model error a property of the fitting procedure? The BASE fit
	is redone on the same 10 episodes (data.npz) without the simulation half and/or with 10,000 updates; errors on this seed's pooled
	evaluation episodes (rec_*.npz, held out for every model), all windows and fallen-start windows. No rollouts."""
	task, cond = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/{a.cell}/s{s:02d}'
	if not os.path.exists(f'{folder}/done.json') or os.path.exists(f'{folder}/alt.json'):
		print('skip', folder, flush=True)
		return
	cfg, env, agent0, sh = make16(task)
	sim = load_sim(task)
	d = np.load(f'{folder}/data.npz')
	data = {k: d[k] for k in ('obs', 'act', 'rew')}
	recs = [np.load(f'{folder}/rec_{k}.npz') for k in ['PRE'] + CLASSES]
	obs = np.concatenate([r['obs'] for r in recs], 0)
	act = np.concatenate([r['act'] for r in recs], 0)
	fl = np.concatenate([r['fallen'] for r in recs], 0)
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)
	out = dict(data_fallen=float(d['fallen'].mean()))
	base = fresh(cfg)
	base.model._dynamics.load_state_dict(torch.load(f'{folder}/models.pt', map_location='cuda')['BASE'])
	out['BASE'] = window_error(base.model, base.model._dynamics, None, cfg, obs, act, start)
	for name, (mix, steps) in ALT.items():
		ag = finetune_mix(cfg, data, sim, s, steps)[0] if mix else fit_real(cfg, data, s, steps)
		out[name] = window_error(ag.model, ag.model._dynamics, None, cfg, obs, act, start)
		print(a.cell, s, name, {k: round(v, 5) for k, v in out[name].items() if k != 'n_fallen'}, flush=True)
	dump(f'{folder}/alt.json', out)


# ----------------------------------------------------------------------------- summary (registered analysis, design 21 §5)

def cmd_summarize(a):
	L, S = ['# 설계 21 결과 요약 (자동 생성, `d21.py summarize`)\n'], {}
	fmt = lambda iv: f'{iv["mean"]:+.1f} [{iv["t"][0]:+.1f}, {iv["t"][1]:+.1f}]'
	L.append('팔은 같은 실데이터 10 에피소드에 맞춘 모델의 종류다. 배치는 모두 합의 planner다. 구간은 seed 단위 t 구간 97.5 %다.\n')
	verd = {}
	for cell in CELLS:
		runs = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/{cell}/s*/done.json'))]
		if not runs:
			continue
		n = len(runs)
		ev = lambda r, arm, c, k: float(np.mean([e[k] for e in r[r['selected'] if arm == 'SEL' else arm][c]['episodes']]))
		dep = {arm: np.array([ev(r, arm, 'shift', 'ret') for r in runs]) for arm in ['PRE'] + ARMS}
		nom = {arm: np.array([ev(r, arm, 'nominal', 'ret') for r in runs]) for arm in ['PRE'] + ARMS}
		ora = [denom(cell, r['seed']) for r in runs]
		have_ora = all(o is not None for o in ora)
		C = S[cell] = dict(n_seeds=n, ora=float(np.mean(ora)) if have_ora else None)
		fam = '모듈이 표현하는 변화' if IN_FAMILY[cell] else '모듈이 표현하지 못하는 변화'
		L.append(f'\n## {SHORT[cell]} (seed {n}개, {fam})\n')
		L.append('| 팔 | 배치 return | − 적응 없음 | 넘어짐 사건 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
		L.append('|---|---|---|---|---|---|')
		for arm in ['PRE'] + ARMS:
			q = lambda k: float(np.mean([ev(r, arm, 'shift', k) for r in runs]))
			L.append(f'| {NAME[arm]} | {dep[arm].mean():.0f} | {(dep[arm] - dep["PRE"]).mean():+.1f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | '
					 f'{q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | {nom[arm].mean():.0f} ({nom[arm].mean() / nom["PRE"].mean():.2f}) |')
			C[arm] = dict(ret=float(dep[arm].mean()), nominal=float(nom[arm].mean()), falls=q('falls'), fallen_frac=q('fallen_frac'),
						  smooth=q('smooth'), effort=q('effort'), angvel_rms=q('angvel_rms'))
		if have_ora:
			L.append(f'| 정확한 dynamics 합의 (설계 20의 측정, seed당 2 에피소드) | {np.mean(ora):.0f} | {fmt(interval(np.array(ora) - dep["PRE"]))} | – | – | – |')
		k0, k1 = interval(dep['SEL'] - dep['PRE']), interval(dep['SEL'] - dep['BASE'])
		v0, v1 = verdict(k0, MARGIN), verdict(k1, 0.0)
		keep_ratio = float(nom['SEL'].mean() / nom['PRE'].mean())
		verd[cell] = (v0, v1, n, keep_ratio)
		C.update(K0=k0, K1=k1, K0_verdict=v0, K1_verdict=v1, V0_ratio=keep_ratio, V0=bool(keep_ratio >= V0_RATIO))
		L.append('\n| 판정 | 비교 (배치 return) | 한계 | seed 단위 평균 [t 구간 97.5 %] | 결과 |')
		L.append('|---|---|---|---|---|')
		L.append(f'| K0 해 없음 | {NAME["SEL"]} − {NAME["PRE"]} | {MARGIN:g} | {fmt(k0)} | {v0} |')
		L.append(f'| K1 이득 | {NAME["SEL"]} − {NAME["BASE"]} | 0 | {fmt(k1)} | {v1} |')
		L.append(f'| V0 보존 | {NAME["SEL"]}의 평소 조건 return / {NAME["PRE"]}의 평소 조건 return | {V0_RATIO:g} 이상 | {keep_ratio:.2f} | {"만족" if keep_ratio >= V0_RATIO else "불만족"} |')
		L.append('\n| 보고 (판정 없음) | seed 단위 평균 [t 구간 97.5 %] |')
		L.append('|---|---|')
		for x, y in (('A', 'BASE'), ('AB', 'BASE'), ('AB', 'A'), ('A', 'PRE'), ('AB', 'PRE'), ('BASE', 'PRE')):
			C[f'{x}-{y}'] = interval(dep[x] - dep[y])
			L.append(f'| {NAME[x]} − {NAME[y]} | {fmt(C[f"{x}-{y}"])} |')
		best = np.array([max(CLASSES, key=lambda c: ev(r, c, 'shift', 'ret')) == r['selected'] for r in runs])
		cnt = {c: int(sum(r['selected'] == c for r in runs)) for c in CLASSES}
		C.update(selected=cnt, selected_is_best=float(best.mean()))
		L.append(f'\n고른 종류(seed 수): ' + ', '.join(f'{NAME[c]} {cnt[c]}' for c in CLASSES) + f'. 고른 종류가 그 seed에서 배치 return이 가장 높은 종류였던 비율 {best.mean():.2f}.')
		ho = {c: float(np.mean([r['held_out'][c] / r['held_out']['PRE'] for r in runs])) for c in CLASSES}
		L.append('떼어 둔 2 에피소드의 consistency loss (적응 없음 = 1): ' + ', '.join(f'{NAME[c]} {ho[c]:.2f}' for c in CLASSES) + '.')
		for k in ('alpha', 'beta', 'bias'):
			v = np.array([r['adapter'][k] for r in runs])
			L.append(f'모듈의 {k} (행동 차원별 seed 평균): ' + ', '.join(f'{x:.2f}' for x in v.mean(0)) + f' (seed 사이 표준편차 최대 {v.std(0).max():.2f})')
		C['adapter'] = {k: [float(x) for x in np.array([r['adapter'][k] for r in runs]).mean(0)] for k in ('alpha', 'beta', 'bias')}
		L.append('\n기전: 이 seed의 평가 에피소드를 모두 모은 데이터(어느 모델도 학습에 쓰지 않음)에서 consistency loss, 지금 방법 = 1.\n')
		L.append('| 모델 | 모든 구간 | 넘어진 상태에서 시작하는 구간 |')
		L.append('|---|---|---|')
		for c in ['PRE'] + CLASSES:
			ra = float(np.mean([r['error'][c]['all'] / r['error']['BASE']['all'] for r in runs]))
			rf = float(np.nanmean([r['error'][c]['fallen'] / r['error']['BASE']['fallen'] for r in runs]))
			L.append(f'| {NAME[c]} | {ra:.2f} | {rf:.2f} |')
			C[f'error_{c}'] = dict(all=ra, fallen=rf)
		alts = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/{cell}/s*/alt.json'))]
		if alts:
			L.append(f'\n§4.1 적응 절차의 다른 설명 (seed {len(alts)}개, 같은 10 에피소드로 다시 맞춘 지금 방법, 평가 에피소드 오차, 지금 방법(sim 반 섞기, 2,000 update) = 1). 수집 데이터의 넘어진 시간 비율 {np.mean([x["data_fallen"] for x in alts]):.2f}.\n')
			L.append('| 맞추는 방법 | 모든 구간 | 넘어진 상태에서 시작하는 구간 |')
			L.append('|---|---|---|')
			for name, lab in (('REAL2k', '실데이터만, 2,000 update'), ('MIX10k', 'sim 반 섞기, 10,000 update'), ('REAL10k', '실데이터만, 10,000 update')):
				ra = float(np.mean([x[name]['all'] / x['BASE']['all'] for x in alts]))
				rf = float(np.nanmean([x[name]['fallen'] / x['BASE']['fallen'] for x in alts]))
				L.append(f'| {lab} | {ra:.2f} | {rf:.2f} |')
				C[f'alt_{name}'] = dict(all=ra, fallen=rf)
	if verd:
		L.append('\n## 주 판정\n')
		for cell, (v0, v1, n, kr) in verd.items():
			L.append(f'- {SHORT[cell]}: K0 {v0}, K1 {v1}, V0 {"만족" if kr >= V0_RATIO else "불만족"} ({kr:.2f}) (seed {n}개)')
		main_ok = verd.get(MAIN, ('', '', 0, 0))[1] == '통과'
		no_harm = all(v[0] != '실패' for v in verd.values())
		kept = all(v[3] >= V0_RATIO for v in verd.values())
		S['claim'] = bool(main_ok and no_harm and kept and len(verd) == len(CELLS))
		L.append(f'- 주장(다리 조건 K1 통과 + 어느 조건에서도 K0 실패 없음 + 모든 조건 V0): **{"성립" if S["claim"] else "성립하지 않음"}**')
		ext = [SHORT[c] for c, (v0, v1, n, kr) in verd.items() if n == 16 and '미결' in (v0, v1)]
		if ext:
			L.append(f'- 연장 규칙(§8): {", ".join(ext)}에 seed 17–32를 한 번 추가한다.')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['run', 'alt', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--r_eps', type=int, default=R_EPS, help='smoke tests only')
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS, help='smoke tests only')
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS, help='smoke tests only')
	ap.add_argument('--ft_steps', type=int, default=FT_STEPS, help='smoke tests only')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--res_dir', default=None)
	a = ap.parse_args()
	if a.res_dir is None:
		a.res_dir = f'{a.out_root}/res'
	dict(run=cmd_run, alt=cmd_alt, summarize=cmd_summarize)[a.cmd](a)
