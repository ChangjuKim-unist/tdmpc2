"""Design 26 (research/docs/design26_feasibility_screen_ko.md): feasibility screen of the two shortlisted method candidates.

S  actuator-equivalence transform (candidate D+). A quadruped position servo whose stiffness is scaled by k,
       force = k * G * (act - l),   act = first-order filter of the command u (time constant tau),   l = actuator length,
   is the nominal servo with the filter state rewritten as act' = k * act + (1 - k) * l and commanded with
       e = k * u + (1 - k) * (l + tau_e * dl/dt).
   The frozen pretrained model is used on the rewritten observation and command; deployment is consensus with the pretrained model
   on the raw observation and action.
     physics   S0: equivalence error inside the simulator (no learned model), chooses tau_e in {0.100, 0.119}
     s         S1 + S2 for one (cell, seed): readout, STRO (true k), STRF (k fitted on design 21's 10 real episodes), 20 + 5 episodes
Q  data scale (gate of candidates B / C): latent dynamics fine-tuned on design 21's 10 real episodes + N episodes from the TRUE
   shifted simulator (design 22's generator), N = 200 and 2,000, 20,000 updates, deployed with consensus.
     pool      one chunk of 125 episodes of the shared pool (env seed 7000 + chunk)
     q         one (cell, seed, N): fit, 20 + 5 episodes, model error on design 21's evaluation episodes
summarize  tables for S and Q (PRE / BASE from design 21, AUG20 from design 22, ORA from designs 20 / 08; same seeds)

Smoke tests must pass --out_root (another folder) and may shorten with --eval_eps / --nom_eps / --steps / --chunk_eps.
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

from d01 import cell_parts, domain_of, dump, phys_of, reseed_env
from d02 import load_sim
from d06 import ConAgent, consensus, plan_value
from d07 import fresh, interval, verdict
from d16 import LEG, make16
from d20 import denom, run_set, summ
from d21 import Windows, rollout_loss, window_error
from d22 import gen_ep

OUT = '/mnt/newssd/cjkim/td/d26'
D21, D22 = '/mnt/newssd/cjkim/td/d21', '/mnt/newssd/cjkim/td/d22'
S_CELLS = ['quadruped-run__leg_0', 'quadruped-run__motor_0.35']
Q_CELLS = ['quadruped-run__leg_0', 'walker-run__friction_0.15']
SHORT = {'quadruped-run__leg_0': 'quadruped 다리 하나 끊김', 'quadruped-run__motor_0.35': 'quadruped 모터 0.35배',
		 'walker-run__friction_0.15': 'walker 마찰 0.15배'}
SEEDS = range(1, 9)
TAUS = (0.100, 0.119)                                                       # continuous-time value; end-of-step match 0.04 / (1 - 0.95 ** 8)
EVAL_EPS, NOM_EPS, FIT_STEPS, K_LR = 20, 5, 2000, 1e-2
Q_STEPS, Q_NS, CHUNKS, CHUNK_EPS = 20_000, (200, 2000), 16, 125
MARGIN, FRAC_C, FRAC_Q, SA_RATIO = -25.0, 0.7, 0.5, 0.5
NQ, NU = 16, 12                                                             # quadruped: hinge joints, actuators
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응 + 합의)', 'STRO': '참값 k의 변환 + 합의', 'STRF': '맞춘 k의 변환 + 합의',
		'ORA': '정확한 dynamics 합의', 'AUG20': '진짜 조건 sim 20 에피소드 (설계 22)', 'AUG200': '진짜 조건 sim 200 에피소드',
		'AUG2000': '진짜 조건 sim 2,000 에피소드'}


# ----------------------------------------------------------------------------- quadruped layout and the transform

def quad_layout(env):
	"""Nominal transmission (actuator length = M @ hinge angles) and command scaling (ctrl = mid + half * action), read from the
	simulator model; the observation is [hinge angles 16, hinge velocities 16, filter state 12, ...]."""
	p = phys_of(env)
	m = p.model
	hinge = np.nonzero(m.jnt_type == 3)[0]
	assert len(hinge) == NQ and m.nu == NU and m.na == NU
	qadr = m.jnt_qposadr[hinge]
	saved = p.get_state().copy()
	M = np.zeros((NU, NQ))
	for j in range(NQ + 1):
		with p.reset_context():
			p.data.qpos[:] = 0
			p.data.qpos[2], p.data.qpos[3] = 1.0, 1.0
			if j < NQ:
				p.data.qpos[qadr[j]] = 1.0
		if j < NQ:
			M[:, j] = p.data.actuator_length
		else:
			assert np.abs(p.data.actuator_length).max() < 1e-9             # no offset
	with p.reset_context():
		p.set_state(saved)
	lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
	return dict(M=M, mid=(lo + hi) / 2, half=(hi - lo) / 2, lo=lo, hi=hi, qadr=qadr, dadr=m.jnt_dofadr[hinge])


def true_k(task, cond):
	kind, k = cond.split('_')
	out = np.ones(NU, np.float32)
	if kind == 'leg':
		out[LEG[task]] = float(k)
	elif kind == 'motor':
		out[:] = float(k)
	else:
		raise ValueError(cond)
	return out


class Transform(torch.nn.Module):
	"""T_k on observations (filter state) and commands (effective action in normalised units)."""

	def __init__(self, lay, tau, k):
		super().__init__()
		f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device='cuda')
		self.M, self.mid, self.half, self.tau = f(lay['M']), f(lay['mid']), f(lay['half']), float(tau)
		self.k = torch.nn.Parameter(f(k).clone())

	def kk(self):
		return self.k.clamp(0, 1.5)

	def obs(self, o):
		k = self.kk()
		length = o[..., :NQ] @ self.M.T
		act = k * o[..., 2 * NQ:2 * NQ + NU] + (1 - k) * length
		return torch.cat([o[..., :2 * NQ], act, o[..., 2 * NQ + NU:]], -1)

	def s(self, o):
		"""(l + tau_e * dl/dt) in normalised command units."""
		return ((o[..., :NQ] + self.tau * o[..., NQ:2 * NQ]) @ self.M.T - self.mid) / self.half

	def e(self, a, s):
		k = self.kk()
		return (k * a + (1 - k) * s).clamp(-1, 1)

	def proj(self, e_star, s):
		"""The command the nominal policy asks for, moved into the reachable interval [(1 - k) s - k, (1 - k) s + k]."""
		k = self.kk()
		c = (1 - k) * s
		return torch.maximum(torch.minimum(e_star, c + k), c - k).clamp(-1, 1)


def str_loss(m, dyn, tf, obs, act, cfg, per_window=False):
	"""3-step latent loss of the frozen dynamics on the rewritten system; obs (H+1) x B x D, act H x B x A. Inputs and targets are
	both rewritten with T_k; s_t is computed from the observation of step t."""
	zs = m.encode(tf.obs(obs), None)
	z, loss = zs[0], 0
	for t in range(cfg.horizon):
		z = dyn(torch.cat([z, tf.e(act[t], tf.s(obs[t]))], dim=-1))
		d = F.mse_loss(z, zs[t + 1], reduction='none').mean(-1) if per_window else F.mse_loss(z, zs[t + 1])
		loss = loss + d * cfg.rho ** t
	return loss / cfg.horizon


def fit_k(cfg, m, dyn0, lay, tau, data, seed, steps):
	torch.manual_seed(seed)
	win = Windows(data)
	tf = Transform(lay, tau, np.ones(NU, np.float32))
	opt = torch.optim.Adam([tf.k], lr=K_LR)
	log = []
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


def fit_readout(cfg, m, lay, tau, sim, seed, steps=2000):
	"""P: latent -> normalised (l + tau_e * dl/dt), nominal-simulation data only (18 episodes to fit, 2 to score)."""
	torch.manual_seed(seed)
	tf = Transform(lay, tau, np.ones(NU, np.float32))
	obs = torch.as_tensor(np.asarray(sim['obs'], np.float32), device='cuda')
	with torch.no_grad():
		z = m.encode(obs.reshape(-1, obs.shape[-1]), None).reshape(obs.shape[0], obs.shape[1], -1)
		y = tf.s(obs)
	ztr, ytr = z[:-2].reshape(-1, z.shape[-1]), y[:-2].reshape(-1, NU)
	zte, yte = z[-2:].reshape(-1, z.shape[-1]), y[-2:].reshape(-1, NU)
	P = torch.nn.Sequential(torch.nn.Linear(z.shape[-1], 256), torch.nn.Mish(), torch.nn.Linear(256, NU)).cuda()
	opt = torch.optim.Adam(P.parameters(), lr=1e-3)
	for _ in range(steps):
		i = torch.randint(0, ztr.shape[0], (512,), device='cuda')
		loss = F.mse_loss(P(ztr[i]), ytr[i])
		loss.backward()
		opt.step()
		opt.zero_grad(set_to_none=True)
	for p in P.parameters():
		p.requires_grad_(False)
	with torch.no_grad():
		r2 = 1 - ((P(zte) - yte) ** 2).mean(0) / yte.var(0)
	return P.eval(), [float(v) for v in r2]


class StrCon:
	"""Consensus planner whose adapted member is the frozen pretrained model on the rewritten system (official agent._plan)."""

	def __init__(self, agent, dyn0, tf, P):
		self.agent, self.dyn0, self.tf, self.P = agent, dyn0, tf, P
		self.clip = []
		agent._estimate_value = self._est

	@torch.no_grad()
	def _value(self, actions):
		cfg, m, tf = self.agent.cfg, self.agent.model, self.tf
		n = actions.shape[1]
		z, s = self.z0.expand(n, -1), self.s0.expand(n, -1)
		G, disc = 0, 1
		for t in range(cfg.horizon):
			e = tf.e(actions[t], s)
			reward = tdmath.two_hot_inv(m.reward(z, e, None), cfg)
			z = self.dyn0(torch.cat([z, e], dim=-1))
			G = G + disc * reward
			disc = disc * self.agent.discount
			s = self.P(z)
		action, _ = m.pi(z, None)
		return G + disc * m.Q(z, tf.proj(action, s), None, return_type='avg')

	@torch.no_grad()
	def _est(self, z, actions, task):
		jx = self._value(actions).nan_to_num(0)
		js = plan_value(self.agent, z, actions, self.dyn0).nan_to_num(0)
		value, _, _ = consensus(js, jx)
		return value

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False):
		o = obs.to('cuda').unsqueeze(0).float()
		self.z0 = self.agent.model.encode(self.tf.obs(o), None)
		self.s0 = self.tf.s(o)
		k = self.tf.kk()
		self.clip.append(float((((1 - k) * self.s0).abs() > 1).float()[:, k < 1].mean()) if bool((k < 1).any()) else 0.0)
		return self.agent.act(obs, t0=t0, eval_mode=eval_mode)


@torch.no_grad()
def str_window_error(m, dyn, tf, cfg, obs, act, start_mask=None):
	"""str_loss per window over all windows of the given episodes (and over the windows whose first state is fallen)."""
	H = cfg.horizon
	obs = torch.as_tensor(np.asarray(obs, np.float32), device='cuda')
	act = torch.as_tensor(np.asarray(act, np.float32), device='cuda')
	E, T = act.shape[:2]
	n = T - H + 1
	O = torch.stack([obs[:, h:h + n].reshape(E * n, -1) for h in range(H + 1)])
	A = torch.stack([act[:, h:h + n].reshape(E * n, -1) for h in range(H)])
	tot = torch.cat([str_loss(m, dyn, tf, O[:, i:i + 8192], A[:, i:i + 8192], cfg, per_window=True) for i in range(0, E * n, 8192)]).cpu().numpy()
	out = dict(all=float(tot.mean()))
	if start_mask is not None:
		mask = np.asarray(start_mask)[:, :n].reshape(-1)
		out.update(fallen=float(tot[mask].mean()) if mask.any() else float('nan'), n_fallen=int(mask.sum()))
	return out


# ----------------------------------------------------------------------------- S0: equivalence inside the simulator

def cmd_physics(a):
	res = {}
	for cell in S_CELLS:
		task, cond = cell_parts(cell)
		cfg, env, agent0, sh = make16(task)
		p, lay = phys_of(env), quad_layout(env)
		k = true_k(task, cond).astype(np.float64)
		eps, d = run_set(agent0, env, sh, domain_of(task), cond, a.phys_eps, True, 6001)
		state, act = d['state'], d['act']
		nq = p.model.nq
		# layout checks on recorded data: observation = [hinge angles, hinge velocities, filter state, ...]
		assert np.allclose(d['obs'][:, :, :NQ], state[:, :, lay['qadr']], atol=1e-5)
		assert np.allclose(d['obs'][:, :, 2 * NQ:2 * NQ + NU], state[:, :, -NU:], atol=1e-5)

		def roll(s0, acts, mode, tau=None, sub=False):
			"""Replay `acts` (H x A, normalised) from simulator state s0; mode 'raw' or 'T' (rewritten state and command)."""
			with p.reset_context():
				p.set_state(s0)
			if mode == 'T':
				p.data.act[:] = k * p.data.act + (1 - k) * p.data.actuator_length
			out, clipped = [], []
			for u in acts:
				u_ctrl = lay['mid'] + lay['half'] * u
				for i in range(8):
					if mode == 'raw':
						c = u_ctrl
					elif sub or i == 0:
						c_raw = k * u_ctrl + (1 - k) * (p.data.actuator_length + tau * p.data.actuator_velocity)
						if i == 0:
							clipped.append(((c_raw < lay['lo']) | (c_raw > lay['hi']))[k < 1])
						c = np.clip(c_raw, lay['lo'], lay['hi'])
					p.set_control(c)
					p.step(1)
				out.append(p.get_state().copy())
			return np.stack(out), (np.stack(clipped) if clipped else None)

		variants = {'SELF': ('shift', 'raw', None, False), 'NOM': ('nominal', 'raw', None, False), 'TSUB': ('nominal', 'T', 0.1, True)}
		variants.update({f'T{int(round(t * 1000))}': ('nominal', 'T', t, False) for t in TAUS})
		err = {v: dict(q1=[], q3=[], v3=[], clip=[]) for v in variants}
		for e in range(state.shape[0]):
			for t in range(50, act.shape[1] - 3, 5):
				true = state[e, t + 1:t + 4]
				for v, (c, mode, tau, sub) in variants.items():
					sh.set(cond if c == 'shift' else 'nominal')
					out, clipped = roll(state[e, t], act[e, t:t + 3], mode, tau, sub)
					dq = out[:, lay['qadr']] - true[:, lay['qadr']]
					err[v]['q1'].append(float(np.sqrt((dq[0] ** 2).mean())))
					err[v]['q3'].append(float(np.sqrt((dq[2] ** 2).mean())))
					err[v]['v3'].append(float(np.linalg.norm(out[2, nq:nq + 3] - true[2, nq:nq + 3])))
					if clipped is not None:
						err[v]['clip'].append(float(clipped.mean()))
		sh.set('nominal')
		res[cell] = {v: {m: (float(np.mean(x)) if x else None) for m, x in e.items()} for v, e in err.items()}
		res[cell]['return'] = float(np.mean([x['ret'] for x in eps]))
		res[cell]['n_starts'] = len(err['NOM']['q3'])
		print(cell, json.dumps(res[cell], indent=1), flush=True)
	tot = {t: float(np.mean([res[c][f'T{int(round(t * 1000))}']['q3'] / res[c]['NOM']['q3'] for c in S_CELLS])) for t in TAUS}
	res['tau'] = min(TAUS, key=lambda t: tot[t])
	res['tau_score'] = {str(t): v for t, v in tot.items()}
	os.makedirs(a.out_root, exist_ok=True)
	dump(f'{a.out_root}/physics.json', res)
	print('tau_e chosen', res['tau'], res['tau_score'], flush=True)


# ----------------------------------------------------------------------------- S1 + S2

def cmd_s(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/S/{a.cell}/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	tau = json.load(open(f'{a.phys_root}/physics.json'))['tau']
	cfg, env, agent0, sh = make16(task)
	domain, lay = domain_of(task), quad_layout(env)
	for p in agent0.model.parameters():
		p.requires_grad_(False)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	src = f'{a.d21_root}/{a.cell}/s{s:02d}'
	d = np.load(f'{src}/data.npz')
	data = {k: d[k] for k in ('obs', 'act', 'rew')}
	res, t_all = dict(cell=a.cell, seed=s, tau=tau, args=vars(a)), time.time()

	P, r2 = fit_readout(cfg, agent0.model, lay, tau, load_sim(task), s)
	res['readout_r2'] = r2
	kt = true_k(task, cond)
	tfs = {'STRO': Transform(lay, tau, kt)}
	tfs['STRO'].k.requires_grad_(False)
	tfs['STRF'], log = fit_k(cfg, agent0.model, dyn0, lay, tau, data, s, a.steps)
	res.update(k_true=[float(v) for v in kt], k_fit=[float(v) for v in tfs['STRF'].kk()], fit_log=log[-1] if log else None,
			   fit_loss_at_true=float(np.mean([float(str_loss(agent0.model, dyn0, tfs['STRO'], *Windows(data).sample(cfg.batch_size, cfg.horizon)[:2], cfg))
												for _ in range(20)])))
	print(a.cell, s, 'readout R2 min', round(min(r2), 3), 'k_fit', [round(v, 2) for v in res['k_fit']], flush=True)

	# S1: latent error on design 21's pooled evaluation episodes of this seed (report only; targets differ between arms)
	recs = [np.load(f'{src}/rec_{k}.npz') for k in ('PRE', 'BASE', 'A', 'AB')]
	obs = np.concatenate([r['obs'] for r in recs], 0)
	act = np.concatenate([r['act'] for r in recs], 0)
	fl = np.concatenate([r['fallen'] for r in recs], 0)
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)
	base = fresh(cfg)
	base.model._dynamics.load_state_dict(torch.load(f'{src}/models.pt', map_location='cuda')['BASE'])
	res['error'] = {'PRE': window_error(agent0.model, dyn0, None, cfg, obs, act, start),
					'BASE': window_error(base.model, base.model._dynamics, None, cfg, obs, act, start)}
	for arm, tf in tfs.items():
		res['error'][arm] = str_window_error(agent0.model, dyn0, tf, cfg, obs, act, start)
	print(a.cell, s, 'error', {k: round(v['all'], 5) for k, v in res['error'].items()}, flush=True)
	del base

	# S2: closed loop
	for arm, tf in tfs.items():
		actor = StrCon(fresh(cfg), dyn0, tf, P)
		out = {}
		for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
			t0 = time.time()
			actor.clip = []
			eps, rec = run_set(actor, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
			out[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t0, clip=float(np.mean(actor.clip)))
			if c == 'shift':
				np.savez_compressed(f'{folder}/rec_{arm}.npz', obs=rec['obs'].astype(np.float32), act=rec['act'].astype(np.float32),
									rew=rec['rew'].astype(np.float32), fallen=rec['fallen'])
			print(a.cell, s, arm, c, {k: round(v, 2) for k, v in out[c]['summary'].items()}, f'{out[c]["seconds"]:.0f}s', flush=True)
		res[arm] = out
		dump(f'{folder}/partial.json', res)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)
	print(a.cell, s, 'done', f'{res["seconds"]:.0f}s', flush=True)


# ----------------------------------------------------------------------------- Q: data scale

def cmd_pool(a):
	task, cond = cell_parts(a.cell)
	f = f'{a.out_root}/pool/{a.cell}/chunk_{a.chunk:02d}.npz'
	if os.path.exists(f):
		print('exists, skip', f, flush=True)
		return
	os.makedirs(os.path.dirname(f), exist_ok=True)
	cfg, env, agent0, sh = make16(task)
	sh.set(cond)
	reseed_env(env, 7000 + a.chunk)
	torch.manual_seed(7000 + a.chunk)
	rng = np.random.RandomState(7000 + a.chunk)
	t0, eps = time.time(), []
	for i in range(a.chunk_eps):
		eps.append(gen_ep(agent0, env, i % 2 == 1, rng))
		if i % 25 == 0:
			print(a.cell, a.chunk, i, f'{time.time() - t0:.0f}s', flush=True)
	np.savez_compressed(f + '.tmp.npz', **{k: np.stack([e[k] for e in eps]) for k in ('obs', 'act', 'rew')})
	os.replace(f + '.tmp.npz', f)
	print(a.cell, a.chunk, 'done', f'{time.time() - t0:.0f}s', 'return', float(np.mean([e['rew'].sum() for e in eps])), flush=True)


def load_pool(root, cell, n, chunk_eps):
	parts, have = [], 0
	for j in range(CHUNKS):
		if have >= n:
			break
		d = np.load(f'{root}/pool/{cell}/chunk_{j:02d}.npz')
		assert d['act'].shape[0] == chunk_eps
		parts.append({k: d[k] for k in ('obs', 'act', 'rew')})
		have += chunk_eps
	assert have >= n, (have, n)
	return {k: np.concatenate([x[k] for x in parts], 0)[:n] for k in ('obs', 'act', 'rew')}


def finetune_pool(cfg, data, pool, seed, steps):
	"""Design 02 mix fine-tuning (dynamics only, from the pretrained checkpoint) with the simulation half drawn from `pool`."""
	agent = fresh(cfg)
	torch.manual_seed(seed)
	win, pwin = Windows(data), Windows(pool)
	m = agent.model
	params = list(m._dynamics.parameters())
	opt = torch.optim.Adam(params, lr=cfg.lr)
	log = []
	for step in range(1, steps + 1):
		obs, act, prev = win.sample(cfg.batch_size, cfg.horizon)
		loss = rollout_loss(m, m._dynamics, None, obs, act, prev, cfg)
		sobs, sact, sprev = pwin.sample(cfg.batch_size, cfg.horizon)
		loss_s = rollout_loss(m, m._dynamics, None, sobs, sact, sprev, cfg)
		(0.5 * (loss + loss_s)).backward()
		torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
		opt.step()
		opt.zero_grad(set_to_none=True)
		if step % 1000 == 0:
			log.append(dict(step=step, consistency=float(loss), sim=float(loss_s)))
	return agent, log


def cmd_q(a):
	task, cond = cell_parts(a.cell)
	s, arm = a.seed, f'AUG{a.n}'
	folder = f'{a.out_root}/Q/{a.cell}/s{s:02d}'
	if os.path.exists(f'{folder}/{arm}.json'):
		print('exists, skip', folder, arm, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	cfg, env, agent0, sh = make16(task)
	domain = domain_of(task)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	for p in dyn0.parameters():
		p.requires_grad_(False)
	src = f'{a.d21_root}/{a.cell}/s{s:02d}'
	d = np.load(f'{src}/data.npz')
	data = {k: d[k] for k in ('obs', 'act', 'rew')}
	pool = load_pool(a.pool_root or a.out_root, a.cell, a.n, a.chunk_eps)
	res, t0 = dict(cell=a.cell, seed=s, n=a.n, args=vars(a), pool_return=float(pool['rew'].sum(1).mean())), time.time()
	m, log = finetune_pool(cfg, data, pool, s, a.steps)
	del pool
	res.update(fit=log[-1] if log else None, fit_seconds=time.time() - t0)
	torch.save(m.model._dynamics.state_dict(), f'{folder}/{arm}_dyn.pt')
	con, out = ConAgent(m, dyn0), {}
	for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
		eps, rec = run_set(con, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
		out[c] = dict(summary=summ(eps), episodes=eps)
		print(a.cell, s, arm, c, {k: round(v, 2) for k, v in out[c]['summary'].items()}, flush=True)
	res['eval'] = out
	recs = [np.load(f'{src}/rec_{k}.npz') for k in ('PRE', 'BASE', 'A', 'AB')]
	obs = np.concatenate([r['obs'] for r in recs], 0)
	act = np.concatenate([r['act'] for r in recs], 0)
	fl = np.concatenate([r['fallen'] for r in recs], 0)
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)
	res['error'] = window_error(m.model, m.model._dynamics, None, cfg, obs, act, start)
	res['seconds'] = time.time() - t0
	dump(f'{folder}/{arm}.json', res)
	print(a.cell, s, arm, 'done', f'{res["seconds"]:.0f}s', flush=True)


# ----------------------------------------------------------------------------- summary (registered analysis, design 26 §2.3, §3.2)

QUAL = ('falls', 'fallen_frac', 'smooth', 'effort', 'angvel_rms')
fmt = lambda iv: f'{iv["mean"]:+.1f} [{iv["t"][0]:+.1f}, {iv["t"][1]:+.1f}]'
epm = lambda eps, k='ret': float(np.mean([e[k] for e in eps]))


def arm_rows(L, arms, shift, nominal):
	L.append('| 팔 | 바뀐 조건 return | 넘어짐 횟수 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
	L.append('|---|---|---|---|---|')
	for arm in arms:
		q = lambda k: float(np.mean([epm(e, k) for e in shift[arm]]))
		nom = float(np.mean([epm(e) for e in nominal[arm]]))
		pre = float(np.mean([epm(e) for e in nominal['PRE']]))
		L.append(f'| {NAME[arm]} | {q("ret"):.0f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | {q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | '
				 f'{nom:.0f} ({nom / pre:.2f}) |')


def cmd_summarize(a):
	L, S = ['# 설계 26 결과 요약 (자동 생성, `d26.py summarize`)\n', '구간은 seed 단위 짝 차이의 t 구간 97.5 %다. 적응 없음과 지금 방법은 설계 21, 정확한 dynamics 합의는 설계 20(다리, 마찰)과 설계 08(모터)의 같은 seed 값이다.\n'], {}
	pf = f'{a.out_root}/physics.json'
	if os.path.exists(pf):
		ph = json.load(open(pf))
		S['physics'] = ph
		L.append(f'\n## S0 시뮬레이터 안의 등가 관계 (학습 모델 없음, 고른 τ_e = {ph["tau"]})\n')
		L.append('3스텝 뒤 관절 각도 16개의 RMS 오차(rad). 적응 없음 = 평소 시뮬레이터에 원래 상태와 행동.\n')
		for cell in S_CELLS:
			r = ph[cell]
			L.append(f'\n{SHORT[cell]} (시작점 {r["n_starts"]}개)\n')
			L.append('| 다시 굴린 방법 | 1스텝 오차 | 3스텝 오차 | 적응 없음 대비 (3스텝) | 몸통 속도 오차 (3스텝) | 명령이 잘린 비율 |')
			L.append('|---|---|---|---|---|---|')
			lab = {'SELF': '바뀐 조건 시뮬레이터 (자기 확인)', 'NOM': '적응 없음', 'TSUB': '변환, 물리 스텝마다 갱신 (참고)'}
			lab.update({f'T{int(round(t * 1000))}': f'변환, 행동 스텝 고정, τ_e = {t}' for t in TAUS})
			for v, name in lab.items():
				c = r[v]['clip']
				L.append(f'| {name} | {r[v]["q1"]:.4f} | {r[v]["q3"]:.4f} | {r[v]["q3"] / r["NOM"]["q3"]:.2f} | {r[v]["v3"]:.3f} | {"–" if c is None else f"{c:.3f}"} |')
			ratio = r[f'T{int(round(ph["tau"] * 1000))}']['q3'] / r['NOM']['q3']
			S.setdefault('Sa', {})[cell] = dict(ratio=ratio, ok=bool(ratio <= SA_RATIO))
			L.append(f'\nSa: {ratio:.2f} → {"만족" if ratio <= SA_RATIO else "불만족"} (기준 {SA_RATIO} 이하)')

	# ---- S
	sb = {}
	for cell in S_CELLS:
		runs = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/S/{cell}/s*/done.json'))]
		if not runs:
			continue
		d21 = [json.load(open(f'{a.d21_root}/{cell}/s{r["seed"]:02d}/done.json')) for r in runs]
		shift = {'PRE': [x['PRE']['shift']['episodes'] for x in d21], 'BASE': [x['BASE']['shift']['episodes'] for x in d21]}
		nominal = {'PRE': [x['PRE']['nominal']['episodes'] for x in d21], 'BASE': [x['BASE']['nominal']['episodes'] for x in d21]}
		for arm in ('STRO', 'STRF'):
			shift[arm] = [r[arm]['shift']['episodes'] for r in runs]
			nominal[arm] = [r[arm]['nominal']['episodes'] for r in runs]
		ret = {arm: np.array([epm(e) for e in shift[arm]]) for arm in shift}
		ora = [denom(cell, r['seed']) for r in runs]
		C = S[f'S/{cell}'] = dict(n_seeds=len(runs), ret={k: float(v.mean()) for k, v in ret.items()})
		L.append(f'\n## S2 {SHORT[cell]} (seed {len(runs)}개)\n')
		arm_rows(L, ['PRE', 'BASE', 'STRO', 'STRF'], shift, nominal)
		if all(o is not None for o in ora):
			ora = np.array(ora)
			C['ORA'] = float(ora.mean())
			L.append(f'| {NAME["ORA"]} (seed당 2 에피소드) | {ora.mean():.0f} | – | – | – |')
		L.append('\n| 판정 | 비교 (바뀐 조건 return) | 한계 | seed 단위 평균 [t 구간 97.5 %] | 결과 |')
		L.append('|---|---|---|---|---|')
		iv_b = interval(ret['STRO'] - ret['BASE'])
		v_b = verdict(iv_b, 0.0)
		sb[cell] = v_b
		L.append(f'| Sb 참값 이득 | {NAME["STRO"]} − {NAME["BASE"]} | 0 | {fmt(iv_b)} | {v_b} |')
		iv_c = interval((ret['STRF'] - ret['BASE']) - FRAC_C * (ret['STRO'] - ret['BASE']))
		v_c = verdict(iv_c, 0.0) if v_b == '통과' else '(Sb가 통과하지 않아 판정하지 않음)'
		L.append(f'| Sc 식별 | (맞춘 k − 지금 방법) − {FRAC_C} × (참값 k − 지금 방법) | 0 | {fmt(iv_c)} | {v_c} |')
		C.update(Sb=iv_b, Sb_verdict=v_b, Sc=iv_c, Sc_verdict=v_c)
		L.append('\n| 보고 | seed 단위 평균 [t 구간 97.5 %] | |')
		L.append('|---|---|---|')
		for x, y in (('STRO', 'PRE'), ('STRF', 'PRE'), ('STRF', 'BASE'), ('STRF', 'STRO'), ('BASE', 'PRE')):
			iv = C[f'{x}-{y}'] = interval(ret[x] - ret[y])
			warn = ' 경고: 해 없음 한계 −25 아래' if y == 'PRE' and x != 'BASE' and iv['t'][0] < MARGIN else ''
			L.append(f'| {NAME[x]} − {NAME[y]} | {fmt(iv)} |{warn} |')
		if 'ORA' in C:
			gap = float((ora - ret['BASE']).mean())
			C['closed'] = {arm: float((ret[arm] - ret['BASE']).mean() / gap) for arm in ('STRO', 'STRF')}
			L.append(f'\n닫은 비율 (팔 − 지금 방법) / (정확한 dynamics 합의 − 지금 방법), 격차 {gap:+.0f}: 참값 k {C["closed"]["STRO"]:.2f}, 맞춘 k {C["closed"]["STRF"]:.2f}.')
		kf, kt = np.array([r['k_fit'] for r in runs]), np.array(runs[0]['k_true'])
		C.update(k_fit_mean=[float(v) for v in kf.mean(0)], k_fit_sd=[float(v) for v in kf.std(0)], k_true=[float(v) for v in kt])
		L.append('\n맞춘 k (actuator별 seed 평균, 괄호는 참값): ' + ', '.join(f'{m:.2f} ({t:g})' for m, t in zip(kf.mean(0), kt)) + f'. seed 사이 표준편차 최대 {kf.std(0).max():.2f}.')
		L.append(f'맞춘 k의 손실 / 참값 k의 손실 (실데이터 10 에피소드): {np.mean([r["fit_log"]["loss"] / r["fit_loss_at_true"] for r in runs]):.2f}.')
		L.append(f'readout R² (actuator 중 최소, seed 평균): {np.mean([min(r["readout_r2"]) for r in runs]):.3f}. '
				 f'(1 − k)·s가 명령 범위를 벗어난 비율(바뀐 조건, 첫 스텝): 참값 k {np.mean([r["STRO"]["shift"]["clip"] for r in runs]):.3f}, 맞춘 k {np.mean([r["STRF"]["shift"]["clip"] for r in runs]):.3f}.')
		L.append('\nS1 (보고만, 목표 latent가 팔마다 달라 정확히 같은 양이 아님): 설계 21 평가 에피소드의 3스텝 latent 오차, 지금 방법 = 1.\n')
		L.append('| 모델 | 모든 구간 | 넘어진 상태에서 시작하는 구간 |')
		L.append('|---|---|---|')
		for k in ('PRE', 'BASE', 'STRO', 'STRF'):
			ra = float(np.mean([r['error'][k]['all'] / r['error']['BASE']['all'] for r in runs]))
			rf = float(np.nanmean([r['error'][k]['fallen'] / r['error']['BASE']['fallen'] for r in runs]))
			L.append(f'| {NAME[k] if k != "PRE" else "사전학습 모델"} | {ra:.2f} | {rf:.2f} |')
			C[f'error_{k}'] = dict(all=ra, fallen=rf)
	if len(sb) == len(S_CELLS):
		v = list(sb.values())
		S['D+'] = '이 형태로는 안 됨' if '실패' in v else ('가능성 있음' if '통과' in v else '판단 못 함')
		L.append(f'\n**D+ 가능성 (§2.3): {S["D+"]}** (Sb: ' + ', '.join(f'{SHORT[c]} {x}' for c, x in sb.items()) + ')')

	# ---- Q
	for cell in Q_CELLS:
		seeds = [s for s in SEEDS if all(os.path.exists(f'{a.out_root}/Q/{cell}/s{s:02d}/AUG{n}.json') for n in Q_NS)]
		if not seeds:
			continue
		d21 = [json.load(open(f'{a.d21_root}/{cell}/s{s:02d}/done.json')) for s in seeds]
		d22 = [json.load(open(f'{a.d22_root}/{cell}/s{s:02d}/done.json')) for s in seeds]
		shift = {'PRE': [x['PRE']['shift']['episodes'] for x in d21], 'BASE': [x['BASE']['shift']['episodes'] for x in d21],
				 'AUG20': [x['AUG10k']['eval']['shift']['episodes'] for x in d22]}
		nominal = {'PRE': [x['PRE']['nominal']['episodes'] for x in d21], 'BASE': [x['BASE']['nominal']['episodes'] for x in d21],
				   'AUG20': [x['AUG10k']['eval']['nominal']['episodes'] for x in d22]}
		err = {'BASE': [x['error']['BASE'] for x in d21]}
		for n in Q_NS:
			rs = [json.load(open(f'{a.out_root}/Q/{cell}/s{s:02d}/AUG{n}.json')) for s in seeds]
			shift[f'AUG{n}'] = [r['eval']['shift']['episodes'] for r in rs]
			nominal[f'AUG{n}'] = [r['eval']['nominal']['episodes'] for r in rs]
			err[f'AUG{n}'] = [r['error'] for r in rs]
		ret = {arm: np.array([epm(e) for e in shift[arm]]) for arm in shift}
		ora = np.array([denom(cell, s) for s in seeds], float)
		C = S[f'Q/{cell}'] = dict(n_seeds=len(seeds), ret={k: float(v.mean()) for k, v in ret.items()}, ORA=float(ora.mean()))
		L.append(f'\n## Q {SHORT[cell]} (seed {len(seeds)}개)\n')
		arm_rows(L, ['PRE', 'BASE', 'AUG20', 'AUG200', 'AUG2000'], shift, nominal)
		L.append(f'| {NAME["ORA"]} (seed당 2 에피소드) | {ora.mean():.0f} | – | – | – |')
		iv = interval((ret['AUG2000'] - ret['BASE']) - FRAC_Q * (ora - ret['BASE']))
		lo, hi = iv['t']
		v = '데이터로 닫힌다' if lo > 0 else ('닫히지 않는다' if hi < 0 else '미결')
		C.update(Qa=iv, Qa_verdict=v)
		L.append('\n| 판정 | 비교 (바뀐 조건 return) | 한계 | seed 단위 평균 [t 구간 97.5 %] | 결과 |')
		L.append('|---|---|---|---|---|')
		L.append(f'| Qa | (2,000 에피소드 − 지금 방법) − {FRAC_Q} × (정확한 dynamics 합의 − 지금 방법) | 0 | {fmt(iv)} | {v} |')
		gap = float((ora - ret['BASE']).mean())
		L.append(f'\n| 섞은 진짜 조건 sim 데이터 | − 지금 방법 [t 구간 97.5 %] | 닫은 비율 (격차 {gap:+.0f}) | latent 오차, 지금 방법 = 1 (모든 구간 / 넘어진 시작) |')
		L.append('|---|---|---|---|')
		for arm in ('AUG20', 'AUG200', 'AUG2000'):
			d = C[f'{arm}-BASE'] = interval(ret[arm] - ret['BASE'])
			if arm in err:
				ea = float(np.mean([x['all'] / b['all'] for x, b in zip(err[arm], err['BASE'])]))
				ef = float(np.nanmean([x['fallen'] / b['fallen'] for x, b in zip(err[arm], err['BASE'])]))
				es = f'{ea:.2f} / {ef:.2f}'
			else:
				es = '–'
			L.append(f'| {NAME[arm]} | {fmt(d)} | {d["mean"] / gap:.2f} | {es} |')
		C['AUG2000-AUG200'] = interval(ret['AUG2000'] - ret['AUG200'])
		L.append(f'\n2,000 − 200 에피소드: {fmt(C["AUG2000-AUG200"])}.')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['physics', 's', 'pool', 'q', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--chunk', type=int, default=0)
	ap.add_argument('--n', type=int, default=200)
	ap.add_argument('--phys_eps', type=int, default=2)
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS, help='smoke tests only')
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS, help='smoke tests only')
	ap.add_argument('--steps', type=int, default=None, help='smoke tests only')
	ap.add_argument('--chunk_eps', type=int, default=CHUNK_EPS, help='smoke tests only')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--phys_root', default=None)
	ap.add_argument('--pool_root', default=None)
	ap.add_argument('--d21_root', default=D21)
	ap.add_argument('--d22_root', default=D22)
	ap.add_argument('--res_dir', default=None)
	a = ap.parse_args()
	if a.steps is None:
		a.steps = Q_STEPS if a.cmd == 'q' else FIT_STEPS
	if a.phys_root is None:
		a.phys_root = a.out_root
	if a.res_dir is None:
		a.res_dir = f'{a.out_root}/res'
	dict(physics=cmd_physics, s=cmd_s, pool=cmd_pool, q=cmd_q, summarize=cmd_summarize)[a.cmd](a)
