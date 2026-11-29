"""Design 20 (research/docs/design20_guarded_adaptive_collection_ko.md): the second half of the real data is collected by the
adapted-model planner, and the frozen pretrained agent gets the robot up when it has lain fallen for K consecutive steps.

One process = one (cell, seed). Design 07's protocol with a third collector; within a seed the arms share the round-1 data, M1,
the initial states of round 2 and of evaluation, and differ only in the round-2 collector.
  round 1   5 episodes, un-adapted planner, exploration noise on            (seed 1000 + s)
  M1        design 02 sim-mix fine-tuning of the dynamics on the 5 episodes  (torch seed s)
  round 2   5 episodes per arm, exploration noise on                         (seed 2000 + s)
              CTRL un-adapted planner | ADP ordinary planner with M1 | GRD ADP, plus the takeover of design 19 by the frozen
              pretrained planner | GRDC the same with the consensus planner (sim model vs M1) as the guard
              (after k consecutive fallen steps the guard acts, hands back after m = 2k upright steps; every transition, whoever
               acted, is kept: only the dynamics are trained, so no value is affected). Which guard arm carries the registered
               verdicts is fixed per condition by the §2 guard check before the main runs (guard_<cell>.json).
  M2[arm]   the same fine-tuning from the pretrained checkpoint on the arm's 10 episodes (torch seed s)
  eval      consensus planner (sim model vs M2[arm]; design 06 min rule = design 16 c = 0.5), no noise:
            20 shifted + 5 nominal episodes (seed 3000 + s)
  PRE       un-adapted planner on the same evaluation seeds
  error     each model's official consistency loss on the pooled evaluation episodes of this seed (held out for every model),
            over all windows and over the windows that start in a fallen state
Denominator of the oracle-gain ratio (exact-dynamics consensus, 2 episodes per seed on seeds 3000 + s): measured here with design 16's
code (`exact`), except quadruped motor (design 08, same seeds and code); the ratio is reported only where the denominator's interval
is above 100. Guard k: design 19's k = 3, m = 6, unless the §2 guard check (seeds 101-104) picks another k for a condition.

Commands (from ~/tdmpc2 on gpu1, or td4.sh on gpu4):
  guardcheck   --cell C --seed S (101-104) --guard frozen|con   then  select_guard --cell C   (out-of-parameter conditions)
  run          --cell C --seed S
  exact        --cell C --seed S [--workers 44]
  cheetah      (CPU only) what the collapsed adapted-model collection of designs 07 / 08 in cheetah friction does
  summarize
Smoke tests must pass --out_root (another folder) and may shorten with --r_eps / --eval_eps / --nom_eps / --ft_steps.
The official TD-MPC2 code is imported, not modified. Reward, Q, policy and encoder stay pretrained.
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

from d01 import angvel, cell_parts, domain_of, dump, fallen, phys_of, reseed_env, summary
from d02 import load_sim
from d06 import ConAgent
from d07 import finetune_mix, fresh
from d07 import interval, verdict                                          # 97.5 % (seed extension possible)
from d16 import make16

OUT = '/mnt/newssd/cjkim/td/d20'
CELLS = ['quadruped-run__leg_0', 'walker-run__delay_1', 'quadruped-run__motor_0.35', 'walker-run__friction_0.15']
MAIN_OUT = 'quadruped-run__leg_0'                                          # outside the simulator's parameters; must pass
OUT_PARAM = ['quadruped-run__leg_0', 'walker-run__delay_1']
SEEDS = {'quadruped-run__leg_0': 32}                                        # others 16 (extension to 32 once if undecided)
SHORT = {'quadruped-run__leg_0': 'quadruped 다리 하나 끊김', 'walker-run__delay_1': 'walker 행동 지연 1', 'quadruped-run__motor_0.35': 'quadruped 모터', 'walker-run__friction_0.15': 'walker 마찰'}
ARMS = ['CTRL', 'ADP', 'GRD', 'GRDC']
GUARD_ARMS = ['GRD', 'GRDC']                                                # guard = frozen pretrained planner | consensus planner (d_s vs M1)
NAME = {'PRE': '적응 없음', 'CTRL': '대조 수집', 'ADP': '적응 수집', 'GRD': '얼린 agent가 지키는 적응 수집', 'GRDC': '합의 planner가 지키는 적응 수집',
		'ORA': '정확한 dynamics 합의'}
K, M = 3, 6                                                                 # design 19's registered k, m
R_EPS, EVAL_EPS, NOM_EPS, FT_STEPS = 5, 20, 5, 2000
MARGIN, FALL_MARGIN, RATIO_MIN = -25.0, 0.05, 100.0
K_GRID = (3, 5, 10, 15, 20, 30)
DENOM = {'quadruped-run__leg_0': OUT + '/{cell}/s{s:02d}/eval_CONORA.json',
		 'walker-run__delay_1': OUT + '/{cell}/s{s:02d}/eval_CONORA.json',
		 'quadruped-run__motor_0.35': '/mnt/newssd/cjkim/td/d08/oracle/{cell}/s{s:02d}.json',
		 'walker-run__friction_0.15': OUT + '/{cell}/s{s:02d}/eval_CONORA.json'}
D07 = {'CTRL': 12.7, 'ADP': 45.6, 'ADP-CTRL': 32.9}                         # design 07 / 08, quadruped motor, 16 seeds (vs PRE)


# ----------------------------------------------------------------------------- episodes

def run_ep(actor, env, domain, eval_mode, frozen=None, k=K, m=M):
	"""d01.run_episode, recording actions and fallen flags; with `frozen` the design-19 takeover (k fallen -> frozen acts, m upright ->
	back), the planner's warm start reset at every switch."""
	p = phys_of(env)
	obs, done, t, R = env.reset(), False, 0, 0.0
	rec = dict(obs=[obs.numpy()], state=[p.get_state().copy()], act=[], rew=[], fallen=[], ctrl=[])
	acts, av, tk = [], [], []
	falls, fsteps, prev, ctrl, new, run_f, run_u = 0, 0, False, 'L', True, 0, 0
	while not done:
		a = (actor if ctrl == 'L' else frozen).act(obs, t0=new, eval_mode=eval_mode)
		new = False
		rec['ctrl'].append(ctrl == 'F')
		obs, r, done, _ = env.step(a)
		R += float(r)
		t += 1
		f = bool(fallen(domain, p))
		falls += int(f and not prev)
		fsteps += int(f)
		prev = f
		if frozen is not None:
			if ctrl == 'L':
				run_f = run_f + 1 if f else 0
				if run_f >= k:
					ctrl, new, run_u = 'F', True, 0
					tk.append([t, None, None])
			else:
				run_u = run_u + 1 if not f else 0
				if not f and tk[-1][1] is None:
					tk[-1][1] = t - tk[-1][0]
				if run_u >= m:
					ctrl, new, run_f = 'L', True, 0
					tk[-1][2] = t - tk[-1][0]
		av.append(angvel(domain, p))
		acts.append(a.numpy())
		rec['obs'].append(obs.numpy())
		rec['state'].append(p.get_state().copy())
		rec['act'].append(a.numpy())
		rec['rew'].append(float(r))
		rec['fallen'].append(f)
	A = np.asarray(acts)
	d2 = A[2:] - 2 * A[1:-1] + A[:-2]
	out = dict(ret=R, falls=falls, fallen_frac=fsteps / t, smooth=float((d2 ** 2).sum(1).mean()),
			   effort=float((A ** 2).sum(1).mean()), angvel_rms=float(np.sqrt(np.mean(np.square(av)))))
	if frozen is not None:
		out.update(takeovers=len(tk), frozen_frac=float(np.mean(rec['ctrl'])), tk=tk, T=t)
	return out, rec


def run_set(actor, env, sh, domain, cond, n, eval_mode, seed, frozen=None, k=K, m=M):
	"""d01.run_cond with run_ep (same seeding, so CTRL / ADP / evaluation reproduce design 07's procedure)."""
	sh.set(cond)
	reseed_env(env, seed)
	torch.manual_seed(seed)
	eps, recs = [], []
	for _ in range(n):
		e, rec = run_ep(actor, env, domain, eval_mode, frozen, k, m)
		eps.append(e)
		recs.append(rec)
	d = {k: np.stack([np.asarray(r[k]) for r in recs]) for k in ('obs', 'state', 'act', 'rew', 'fallen', 'ctrl')}
	return eps, d


def summ(eps):
	return summary([{k: v for k, v in e.items() if k not in ('tk',)} for e in eps])


@torch.no_grad()
def window_error(m, cfg, obs, act, start_mask):
	"""Official consistency loss per window (d08.model_error), averaged over all windows and over windows whose start is fallen."""
	H = cfg.horizon
	obs = torch.as_tensor(obs, dtype=torch.float32, device='cuda')
	act = torch.as_tensor(act, dtype=torch.float32, device='cuda')
	E, T = act.shape[:2]
	zs = m.encode(obs.reshape(E * (T + 1), -1), None).reshape(E, T + 1, -1)
	n = T - H + 1
	z = zs[:, :n].reshape(E * n, -1)
	tot = torch.zeros(E * n, device='cuda')
	for h in range(H):
		z = m.next(z, act[:, h:h + n].reshape(E * n, -1), None)
		tot = tot + cfg.rho ** h * F.mse_loss(z, zs[:, h + 1:h + 1 + n].reshape(E * n, -1), reduction='none').mean(-1)
	tot = (tot / H).cpu().numpy()
	mask = np.asarray(start_mask)[:, :n].reshape(-1)
	return dict(all=float(tot.mean()), fallen=float(tot[mask].mean()) if mask.any() else float('nan'), n_fallen=int(mask.sum()))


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
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()                    # pretrained (sim) dynamics, kept aside
	for p in dyn0.parameters():
		p.requires_grad_(False)
	sim = load_sim(task)
	G = cell_guard(a.out_root, a.cell)
	res, t_all = dict(cell=a.cell, seed=s, args=vars(a), guard=G), time.time()
	keep = ('obs', 'act', 'rew')

	def with_dyn(sd):
		ag = fresh(cfg)
		ag.model._dynamics.load_state_dict(sd)
		return ag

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

	eps1, d1 = run_set(agent0, env, sh, domain, cond, a.r_eps, False, 1000 + s)
	res['round1'] = dict(summary=summ(eps1), episodes=eps1)
	m1, log1 = finetune_mix(cfg, {k: d1[k] for k in keep}, sim, s, a.ft_steps)
	sd1 = {n: v.detach().clone() for n, v in m1.model._dynamics.state_dict().items()}
	torch.save(sd1, f'{folder}/M1_dyn.pt')
	res['M1'] = log1[-1] if log1 else None
	print(a.cell, s, 'round1', round(res['round1']['summary']['ret'], 1), 'M1', res['M1'], flush=True)

	res['PRE'], rec_pre = evaluate(agent0, 'PRE')
	recs, sds = {'PRE': rec_pre}, {'M1': sd1}
	for arm in ARMS:
		actor = agent0 if arm == 'CTRL' else with_dyn(sd1)
		guard = agent0 if arm == 'GRD' else (ConAgent(with_dyn(sd1), dyn0) if arm == 'GRDC' else None)
		kk = G['k'].get(arm, K)
		t0 = time.time()
		eps2, d2 = run_set(actor, env, sh, domain, cond, a.r_eps, False, 2000 + s, frozen=guard, k=kk, m=2 * kk)
		np.savez_compressed(f'{folder}/data2_{arm}.npz', **{k: d2[k] for k in d2 if k != 'state'}, state0=d2['state'][:, 0])
		data = {k: np.concatenate([d1[k], d2[k]], 0) for k in keep}
		m2, log2 = finetune_mix(cfg, data, sim, s, a.ft_steps)
		sds[arm] = {n: v.detach().clone() for n, v in m2.model._dynamics.state_dict().items()}
		torch.save(sds[arm], f'{folder}/M2_{arm}_dyn.pt')
		con = ConAgent(m2, dyn0)
		ev, recs[arm] = evaluate(con, arm)
		res[arm] = dict(round2=dict(summary=summ(eps2), episodes=eps2, seconds=time.time() - t0), M2=log2[-1] if log2 else None, eval=ev,
						sim_binds=float(np.nanmean(con.sim_binds)) if con.sim_binds else None)
		print(a.cell, s, arm, 'round2', {k: round(v, 2) for k, v in res[arm]['round2']['summary'].items()}, 'M2', res[arm]['M2'], flush=True)
		dump(f'{folder}/partial.json', res)

	# mechanism: model error on the pooled evaluation episodes of this seed (no model was trained on them)
	obs = np.concatenate([recs[k]['obs'] for k in ['PRE'] + ARMS], 0)
	act = np.concatenate([recs[k]['act'] for k in ['PRE'] + ARMS], 0)
	fl = np.concatenate([recs[k]['fallen'] for k in ['PRE'] + ARMS], 0)
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)       # fallen flag of the window's first observation
	res['error'] = {'PRE': window_error(agent0.model, cfg, obs, act, start)}
	for name, sd in sds.items():
		res['error'][name] = window_error(with_dyn(sd).model, cfg, obs, act, start)
	print(a.cell, s, 'error', {k: (round(v['all'], 5), round(v['fallen'], 5)) for k, v in res['error'].items()}, flush=True)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)
	print(a.cell, s, 'done', f'{res["seconds"]:.0f}s', flush=True)


def cell_guard(root, cell):
	"""Guards of this condition: which guard arm carries the registered verdicts ('main') and each guard's k (m = 2k). Default
	(in-parameter conditions): the frozen guard is main, k = 3 for both. Out-of-parameter conditions: guard_<cell>.json from §2."""
	f = f'{root}/guard_{cell}.json'
	if os.path.exists(f):
		d = json.load(open(f))
		return dict(main=d['main'], k=d['k'], how=d['how'])
	return dict(main='GRD', k={'GRD': K, 'GRDC': K}, how='default (design 19 k, frozen guard)')


def cmd_guardcheck(a):
	"""§2 guard check (before registration's main runs, seeds 101-104, not used in any verdict): round 1 and M1 as in `run`, then the
	guarded M1 collection of round 2 for every k of the grid (m = 2k)."""
	task, cond = cell_parts(a.cell)
	s = a.seed
	f = f'{a.out_root}/guard/{a.cell}/' + ('s' if a.guard == 'frozen' else 'con_s') + f'{s}.json'
	if os.path.exists(f):
		return
	cfg, env, agent0, sh = make16(task)
	domain = domain_of(task)
	sim = load_sim(task)
	eps1, d1 = run_set(agent0, env, sh, domain, cond, a.r_eps, False, 1000 + s)
	m1, _ = finetune_mix(cfg, {key: d1[key] for key in ('obs', 'act', 'rew')}, sim, s, a.ft_steps)
	if a.guard == 'frozen':
		guard = agent0
	else:
		dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
		g = fresh(cfg)
		g.model._dynamics.load_state_dict(m1.model._dynamics.state_dict())
		guard = ConAgent(g, dyn0)
	out = dict(cell=a.cell, seed=s, guard=a.guard, round1=summ(eps1), k={})
	for k in K_GRID:
		eps, _ = run_set(m1, env, sh, domain, cond, a.r_eps, False, 2000 + s, frozen=guard, k=k, m=2 * k)
		out['k'][str(k)] = dict(summary=summ(eps), eps=[dict(T=e['T'], tk=e['tk']) for e in eps])
		print(a.cell, s, 'k', k, {key: round(v, 2) for key, v in summ(eps).items()}, flush=True)
	dump(f, out)


def guard_ratio(eps_list, m):
	tks = [t for e in eps_list for t in e['tk'] if e['T'] - t[0] >= 50 + m]
	ok = [t for t in tks if t[2] is not None and t[2] <= 50 + m]
	return (len(ok) / len(tks)) if tks else float('nan'), len(tks)


def guard_table(runs):
	tab = {}
	for k in K_GRID:
		r, n = guard_ratio([e for x in runs for e in x['k'][str(k)]['eps']], 2 * k)
		tab[k] = dict(ratio=r, n=n, fallen_frac=float(np.mean([x['k'][str(k)]['summary']['fallen_frac'] for x in runs])),
					  ret=float(np.mean([x['k'][str(k)]['summary']['ret'] for x in runs])))
	ok = [k for k in K_GRID if np.isfinite(tab[k]['ratio']) and tab[k]['ratio'] >= 0.8]
	return tab, (K if K in ok else (ok[0] if ok else None))


def cmd_select_guard(a):
	"""§2 rule, per out-of-parameter condition. For each guard, its k: k = 3 if its handback ratio (within 50 + m steps) is >= 0.8,
	otherwise the smallest k of the grid with ratio >= 0.8, otherwise none. Main guard (carries the registered verdicts): the frozen
	agent if it has a k; else the consensus planner if it has a k; else the frozen agent with k = 3, marked 'guard weak'.
	Both guards' checks must be complete (seeds 101-104) before anything is computed."""
	d = f'{a.out_root}/guard/{a.cell}'
	fr = sorted(glob.glob(f'{d}/s*.json'))
	co = sorted(glob.glob(f'{d}/con_s*.json'))
	if len(fr) < 4 or len(co) < 4:
		print(a.cell, f'guard check incomplete (frozen {len(fr)} / 4, consensus {len(co)} / 4); nothing computed')
		return
	tabs, ks = {}, {}
	for arm, files in (('GRD', fr), ('GRDC', co)):
		tabs[arm], ks[arm] = guard_table([json.load(open(f)) for f in files])
		for k, v in tabs[arm].items():
			print(a.cell, arm, f'k{k}: handback ratio {v["ratio"]:.2f} (n {v["n"]}), fallen {v["fallen_frac"]:.3f}, return {v["ret"]:.0f}')
	if ks['GRD'] is not None:
		main, how = 'GRD', 'frozen agent guards (it has a k with ratio >= 0.8)'
	elif ks['GRDC'] is not None:
		main, how = 'GRDC', 'consensus planner guards (frozen agent has no k with ratio >= 0.8)'
	else:
		main, how = 'GRD', 'guard weak: neither guard reached 0.8; frozen agent with k = 3'
	k = {arm: (ks[arm] if ks[arm] is not None else K) for arm in GUARD_ARMS}
	dump(f'{a.out_root}/guard_{a.cell}.json', dict(main=main, k=k, how=how, table={arm: {str(kk): v for kk, v in t.items()} for arm, t in tabs.items()}))
	print(a.cell, 'main guard', main, 'k', k, how)


def cmd_exact(a):
	from d16 import cmd_exact as exact16
	a.planner = 'CONORA'
	exact16(a)


# ----------------------------------------------------------------------------- cheetah side analysis (§5, no verdict)

def cmd_cheetah(a):
	"""Designs 07 / 08, cheetah friction, round-2 collections: CTRL (un-adapted) vs ADP (M1 planner). Per step: reward, torso pitch
	(qpos[2]), forward velocity (qvel[0]), share of saturated actions; per episode: when the return falls behind."""
	cell = 'cheetah-run__friction_0.15'
	rows = {}
	for arm in ('CTRL', 'ADP'):
		R, P, V, S, early = [], [], [], [], []
		for f in sorted(glob.glob(f'/mnt/newssd/cjkim/td/d07/{cell}/s*/data2_{arm}.npz')):
			d = np.load(f)
			st, act, rew = d['state'], d['act'], d['rew']
			nq = (st.shape[-1]) // 2
			R.append(rew.mean())
			P.append(np.abs(st[:, 1:, 2]).mean())
			V.append(st[:, 1:, nq].mean())
			S.append((np.abs(act) > 0.99).mean())
			early.append(rew[:, :100].mean())
		rows[arm] = dict(reward=float(np.mean(R)), first100_reward=float(np.mean(early)), abs_pitch=float(np.mean(P)),
						 forward_vel=float(np.mean(V)), saturated=float(np.mean(S)), n=len(R))
	os.makedirs(a.res_dir, exist_ok=True)
	dump(f'{a.res_dir}/cheetah_collect.json', rows)
	print(json.dumps(rows, indent=1))


# ----------------------------------------------------------------------------- summary (registered analysis, design 20 §5)

def denom(cell, s):
	f = DENOM[cell].format(cell=cell, s=s)
	if not os.path.exists(f):
		return None
	d = json.load(open(f))
	return float(d['shift']['summary']['ret'] if 'shift' in d else d['summary']['ret'])


def boot_ratio(num, den, seed=0):
	"""Ratio of seed means with a seed-bootstrap 97.5 % percentile interval."""
	num, den = np.asarray(num, float), np.asarray(den, float)
	n = len(num)
	idx = np.random.RandomState(seed).randint(0, n, (10000, n))
	bs = num[idx].mean(1) / den[idx].mean(1)
	return float(num.mean() / den.mean()), [float(v) for v in np.percentile(bs, [1.25, 98.75])]


def cmd_summarize(a):
	L, S = ['# 설계 20 결과 요약 (자동 생성, `d20.py summarize`)\n'], {}
	fmt = lambda iv: f'{iv["mean"]:+.1f} [{iv["t"][0]:+.1f}, {iv["t"][1]:+.1f}]'
	fmt3 = lambda iv: f'{iv["mean"]:+.3f} [{iv["t"][0]:+.3f}, {iv["t"][1]:+.3f}]'
	L.append('팔은 둘째 수집 라운드(5 에피소드)를 누가 모았는가다. 배치는 모두 합의 planner다. 구간은 seed 단위 t 구간 97.5 %다.\n')
	for cell in CELLS:
		runs = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/{cell}/s*/done.json'))]
		if not runs:
			continue
		n = len(runs)
		ev = lambda r, arm, c, k: float(np.mean([e[k] for e in (r['PRE'] if arm == 'PRE' else r[arm]['eval'])[c]['episodes']]))
		dep = {arm: np.array([ev(r, arm, 'shift', 'ret') for r in runs]) for arm in ['PRE'] + ARMS}
		nom = {arm: np.array([ev(r, arm, 'nominal', 'ret') for r in runs]) for arm in ['PRE'] + ARMS}
		col = {arm: np.array([r[arm]['round2']['summary']['ret'] for r in runs]) for arm in ARMS}
		colf = {arm: np.array([r[arm]['round2']['summary']['fallen_frac'] for r in runs]) for arm in ARMS}
		ora = [denom(cell, r['seed']) for r in runs]
		G = runs[0]['guard']
		main = G['main']
		other = [g for g in GUARD_ARMS if g != main][0]
		C = S[cell] = dict(n_seeds=n, guard=G)
		have_ora = all(o is not None for o in ora)
		gap_iv = interval(np.array(ora) - dep['PRE']) if have_ora else None
		use_ratio = bool(gap_iv is not None and gap_iv['t'][0] > RATIO_MIN)
		C['ora'] = float(np.mean(ora)) if have_ora else None
		L.append(f'\n## {SHORT[cell]} (seed {n}개, 주 지킴이: {NAME[main]}, k = {G["k"]["GRD"]} (얼린 agent) / {G["k"]["GRDC"]} (합의 planner), m = 2k; {G["how"]})\n')
		L.append('| 팔 | 배치 return | − 적응 없음 | oracle 이득 실현 비율 | 넘어짐 사건 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return | 둘째 라운드 수집 return (넘어져 있는 시간) |')
		L.append('|---|---|---|---|---|---|---|---|')
		for arm in ['PRE'] + ARMS:
			q = lambda k: float(np.mean([ev(r, arm, 'shift', k) for r in runs]))
			c2 = '–' if arm == 'PRE' else f'{col[arm].mean():.0f} ({colf[arm].mean():.3f})'
			if use_ratio and arm != 'PRE':
				rt, ri = boot_ratio(dep[arm] - dep['PRE'], np.array(ora) - dep['PRE'])
				rs = f'{rt:.2f} [{ri[0]:.2f}, {ri[1]:.2f}]'
				C.setdefault('ratio', {})[arm] = [rt] + ri
			else:
				rs = '–'
			L.append(f'| {NAME[arm]} | {dep[arm].mean():.0f} | {dep[arm].mean() - dep["PRE"].mean():+.1f} | {rs} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | '
					 f'{q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | {nom[arm].mean():.0f} | {c2} |')
		if have_ora:
			L.append(f'| {NAME["ORA"]} (seed당 2 에피소드) | {C["ora"]:.0f} | {fmt(gap_iv)} | 1 | – | – | – | – |')
			if not use_ratio:
				L.append(f'\n분모(정확한 dynamics 합의 − 적응 없음)의 아래 끝이 {RATIO_MIN:.0f} 이하라 실현 비율을 쓰지 않고 차이로 적는다.')
		T = C['tests'] = {}
		T['J0'] = interval(dep[main] - dep['PRE'])
		T['J1'] = interval(dep[main] - dep['CTRL'])
		T['J3f'] = interval(colf[main] - colf['CTRL'])
		T['o_J0'] = interval(dep[other] - dep['PRE'])
		T['o_J1'] = interval(dep[other] - dep['CTRL'])
		T['o_J3f'] = interval(colf[other] - colf['CTRL'])
		T['adp_gain'] = interval(dep['ADP'] - dep['CTRL'])
		T['J2'] = interval(dep[main] - 0.5 * (dep['ADP'] + dep['CTRL']))
		T['col_r'] = interval(col[main] - col['CTRL'])
		T['vs_adp_r'] = interval(col[main] - col['ADP'])
		T['vs_adp_f'] = interval(colf[main] - colf['ADP'])
		v = {'J0': verdict(T['J0'], MARGIN), 'J1': verdict(T['J1'], 0.0), 'adp_gain': verdict(T['adp_gain'], 0.0)}
		lo, hi = T['J3f']['t']
		v['J3f'] = '통과' if hi < FALL_MARGIN else ('실패' if lo > FALL_MARGIN else '미결')
		trio = (v['J0'], v['J1'], v['J3f'])
		cond_v = '통과' if trio == ('통과',) * 3 else ('실패' if '실패' in trio else '미결')
		C['verdicts'] = dict(**v, condition=cond_v)
		L.append('\n| 판정 | 비교 | 한계 | seed 단위 평균 [t 구간 97.5 %] | 결과 |')
		L.append('|---|---|---|---|---|')
		L.append(f'| J0 해 없음 | {NAME[main]} − 적응 없음 (배치 return) | {MARGIN:.0f} | {fmt(T["J0"])} | {v["J0"]} |')
		L.append(f'| J1 이득 | {NAME[main]} − 대조 수집 (배치 return) | 0 | {fmt(T["J1"])} | {v["J1"]} |')
		L.append(f'| J3 넘어짐 비용 | 수집 중 넘어져 있는 시간: {NAME[main]} − 대조 수집 | +{FALL_MARGIN} 미만 | {fmt3(T["J3f"])} | {v["J3f"]} |')
		lo2, hi2 = T['o_J3f']['t']
		L.append(f'| (보고) 다른 지킴이의 J0 | {NAME[other]} − 적응 없음 | {MARGIN:.0f} | {fmt(T["o_J0"])} | ({verdict(T["o_J0"], MARGIN)}) |')
		L.append(f'| (보고) 다른 지킴이의 J1 | {NAME[other]} − 대조 수집 | 0 | {fmt(T["o_J1"])} | ({verdict(T["o_J1"], 0.0)}) |')
		L.append(f'| (보고) 다른 지킴이의 J3 | 수집 중 넘어져 있는 시간: {NAME[other]} − 대조 수집 | +{FALL_MARGIN} 미만 | {fmt3(T["o_J3f"])} | '
				 f'({"통과" if hi2 < FALL_MARGIN else ("실패" if lo2 > FALL_MARGIN else "미결")}) |')
		L.append(f'\n**조건 판정 (J0, J1, J3 모두): {cond_v}**\n')
		L.append('| 보고 (판정 없음) | 비교 | seed 단위 평균 [t 구간 97.5 %] |')
		L.append('|---|---|---|')
		L.append(f'| 적응 수집의 이득 | 적응 수집 − 대조 수집 (배치 return) | {fmt(T["adp_gain"])} |')
		if v['adp_gain'] == '통과':
			rt, ri = boot_ratio(dep[main] - dep['CTRL'], dep['ADP'] - dep['CTRL'])
			C['preserve'] = [rt] + ri
			L.append(f'| 이득 보존 비율 | (지키는 − 대조) / (적응 − 대조), seed bootstrap 97.5 % | {rt:.2f} [{ri[0]:.2f}, {ri[1]:.2f}] |')
		else:
			L.append('| 이득 보존 비율 | 적응 수집의 이득이 서지 않아 해당 없음 | – |')
		L.append(f'| 이득 보존 대비 | 지키는 − (적응 + 대조)/2 | {fmt(T["J2"])} |')
		L.append(f'| 수집 return 비용 | 지키는 적응 수집 − 대조 수집 | {fmt(T["col_r"])} |')
		L.append(f'| 지키지 않는 쪽과 | 수집 return: 지키는 − 적응 수집 | {fmt(T["vs_adp_r"])} |')
		L.append(f'| 지키지 않는 쪽과 | 수집 중 넘어져 있는 시간: 지키는 − 적응 수집 | {fmt3(T["vs_adp_f"])} |')
		keep = {arm: float(nom[arm].mean() / nom['PRE'].mean()) for arm in ARMS}
		L.append('\n보존(평소 조건 return / 적응 없음의 평소 조건 return): ' + ', '.join(f'{NAME[arm]} {keep[arm]:.2f}' for arm in ARMS) + '.')
		for g in GUARD_ARMS:
			gr, gn = guard_ratio([e for r in runs for e in r[g]['round2']['episodes']], 2 * G['k'][g])
			C.setdefault('getup', {})[g] = dict(takeovers=gn, success=gr, guard_frac=float(np.mean([r[g]['round2']['summary']['frozen_frac'] for r in runs])))
			L.append(f'{NAME[g]}의 넘겨받기: {gn}번(끝이 50 + m 스텝 이상 남은 것), 50 + m 스텝 안에 돌려주기까지 간 비율 {gr:.2f}, '
					 f'지킴이가 움직인 스텝 비율 {C["getup"][g]["guard_frac"]:.3f}.')
		L.append('\n기전: 이 seed의 평가 에피소드를 모두 모은 데이터(어느 모델도 학습에 쓰지 않음)에서 공식 consistency loss, 첫 라운드 모델 = 1.\n')
		L.append('| 모델 | 모든 구간 | 넘어진 상태에서 시작하는 구간 |')
		L.append('|---|---|---|')
		for name in ['PRE', 'M1'] + ARMS:
			ra = np.mean([r['error'][name]['all'] / r['error']['M1']['all'] for r in runs])
			rf = np.nanmean([r['error'][name]['fallen'] / r['error']['M1']['fallen'] for r in runs])
			C.setdefault('error', {})[name] = dict(all=float(ra), fallen=float(rf))
			lab = {'PRE': '사전학습', 'M1': '첫 라운드 모델'}.get(name, f'둘째 모델 ({NAME.get(name)})')
			L.append(f'| {lab} | {ra:.2f} | {rf:.2f} |')
		if cell == 'quadruped-run__motor_0.35':
			L.append(f'\n설계 07과의 비교(적응 없음 대비 배치 return): 대조 수집 {dep["CTRL"].mean() - dep["PRE"].mean():+.1f} (설계 07 {D07["CTRL"]:+.1f}), '
					 f'적응 수집 {dep["ADP"].mean() - dep["PRE"].mean():+.1f} ({D07["ADP"]:+.1f}), 적응 − 대조 {T["adp_gain"]["mean"]:+.1f} ({D07["ADP-CTRL"]:+.1f}).')
	cv = {c: S[c]['verdicts'] for c in CELLS if c in S}
	if len(cv) == len(CELLS):
		claim = cv[MAIN_OUT]['condition'] == '통과' and not any(cv[c]['J0'] == '실패' for c in CELLS)
		wide = claim and all(cv[c]['condition'] == '통과' for c in OUT_PARAM)
		S['primary'] = dict(conditions={c: cv[c]['condition'] for c in CELLS}, claim=claim, both_out=wide)
		L.append('\n## 주 판정\n')
		for c in CELLS:
			L.append(f'- {SHORT[c]}: **{cv[c]["condition"]}** (J0 {cv[c]["J0"]}, J1 {cv[c]["J1"]}, J3 {cv[c]["J3f"]})')
		L.append(f'- 주장(다리 조건 통과 + 어느 조건에서도 J0 실패 없음): **{"성립" if claim else "성립하지 않음"}**; J0 통과 조건 {sum(cv[c]["J0"] == "통과" for c in CELLS)} / {len(CELLS)}')
		if claim:
			L.append(f'- 범위: 행동 지연 조건도 통과하면 "파라미터 밖 두 조건": **{"그렇다" if wide else "아니다"}**')
		ext = [SHORT[c] for c in CELLS if cv[c]['condition'] == '미결' and S[c]['n_seeds'] <= 16]
		if ext:
			L.append(f'- 연장 규칙(§6): {", ".join(ext)}에 seed 17–32를 한 번 추가한다.')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['run', 'guardcheck', 'select_guard', 'exact', 'cheetah', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--r_eps', type=int, default=R_EPS, help='smoke tests only')
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS, help='smoke tests only')
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS, help='smoke tests only')
	ap.add_argument('--ft_steps', type=int, default=FT_STEPS, help='smoke tests only')
	ap.add_argument('--workers', type=int, default=44)
	ap.add_argument('--eps', type=int, default=2)
	ap.add_argument('--guard', choices=['frozen', 'con'], default='frozen')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--res_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'd20'))
	a = ap.parse_args()
	dict(run=cmd_run, guardcheck=cmd_guardcheck, select_guard=cmd_select_guard, exact=cmd_exact, cheetah=cmd_cheetah, summarize=cmd_summarize)[a.cmd](a)
