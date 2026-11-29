"""Design 20 (research/docs/design20_guarded_adaptive_collection_ko.md): the second half of the real data is collected by the
adapted-model planner, and the frozen pretrained agent gets the robot up when it has lain fallen for K consecutive steps.

One process = one (cell, seed). Design 07's protocol with a third collector; within a seed the arms share the round-1 data, M1,
the initial states of round 2 and of evaluation, and differ only in the round-2 collector.
  round 1   5 episodes, un-adapted planner, exploration noise on            (seed 1000 + s)
  M1        design 02 sim-mix fine-tuning of the dynamics on the 5 episodes  (torch seed s)
  round 2   5 episodes per arm, exploration noise on                         (seed 2000 + s)
              CTRL un-adapted planner | ADP ordinary planner with M1 | GRD ADP, plus the takeover of design 19
              (after K consecutive fallen steps the frozen pretrained planner acts, hands back after M upright steps;
               every transition, whoever acted, is kept: only the dynamics are trained, so no value is affected)
  M2[arm]   the same fine-tuning from the pretrained checkpoint on the arm's 10 episodes (torch seed s)
  eval      consensus planner (sim model vs M2[arm]; design 06 min rule = design 16 c = 0.5), no noise:
            20 shifted + 5 nominal episodes (seed 3000 + s)
  PRE       un-adapted planner on the same evaluation seeds
  error     each model's official consistency loss on the pooled evaluation episodes of this seed (held out for every model),
            over all windows and over the windows that start in a fallen state
Denominator of the oracle-gain ratio (exact-dynamics consensus, 2 episodes per seed on seeds 3000 + s): quadruped leg from design 16,
quadruped motor from design 08, walker friction measured here with design 16's code (`exact`).

Commands (from ~/tdmpc2 on gpu1, or td4.sh on gpu4):
  run       --cell C --seed S
  exact     --cell walker-run__friction_0.15 --seed S [--workers 44]
  cheetah   (CPU only) what the collapsed adapted-model collection of designs 07 / 08 in cheetah friction does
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
from d08 import interval, verdict
from d16 import make16

OUT = '/mnt/newssd/cjkim/td/d20'
CELLS = ['quadruped-run__leg_0', 'quadruped-run__motor_0.35', 'walker-run__friction_0.15']
MAIN_OUT = 'quadruped-run__leg_0'                                          # outside the simulator's parameters; must pass
SHORT = {'quadruped-run__leg_0': 'quadruped 다리 하나 끊김', 'quadruped-run__motor_0.35': 'quadruped 모터', 'walker-run__friction_0.15': 'walker 마찰'}
ARMS = ['CTRL', 'ADP', 'GRD']
NAME = {'PRE': '적응 없음', 'CTRL': '대조 수집', 'ADP': '적응 수집', 'GRD': '지키는 적응 수집', 'ORA': '정확한 dynamics 합의'}
K, M = 3, 6                                                                 # design 19's registered k, m
R_EPS, EVAL_EPS, NOM_EPS, FT_STEPS = 5, 20, 5, 2000
MARGIN, FALL_MARGIN = -25.0, 0.02
DENOM = {'quadruped-run__leg_0': '/mnt/newssd/cjkim/td/d16/{cell}/s{s:02d}/eval_CONORA.json',
		 'quadruped-run__motor_0.35': '/mnt/newssd/cjkim/td/d08/oracle/{cell}/s{s:02d}.json',
		 'walker-run__friction_0.15': OUT + '/{cell}/s{s:02d}/eval_CONORA.json'}
D07 = {'CTRL': 12.7, 'ADP': 45.6, 'ADP-CTRL': 32.9}                         # design 07 / 08, quadruped motor, 16 seeds (vs PRE)


# ----------------------------------------------------------------------------- episodes

def run_ep(actor, env, domain, eval_mode, frozen=None):
	"""d01.run_episode, recording actions and fallen flags; with `frozen` the design-19 takeover (K fallen -> frozen acts, M upright ->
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
				if run_f >= K:
					ctrl, new, run_u = 'F', True, 0
					tk.append([t, None, None])
			else:
				run_u = run_u + 1 if not f else 0
				if not f and tk[-1][1] is None:
					tk[-1][1] = t - tk[-1][0]
				if run_u >= M:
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
	m = dict(ret=R, falls=falls, fallen_frac=fsteps / t, smooth=float((d2 ** 2).sum(1).mean()),
			 effort=float((A ** 2).sum(1).mean()), angvel_rms=float(np.sqrt(np.mean(np.square(av)))))
	if frozen is not None:
		m.update(takeovers=len(tk), frozen_frac=float(np.mean(rec['ctrl'])), tk=tk, T=t)
	return m, rec


def run_set(actor, env, sh, domain, cond, n, eval_mode, seed, frozen=None):
	"""d01.run_cond with run_ep (same seeding, so CTRL / ADP / evaluation reproduce design 07's procedure)."""
	sh.set(cond)
	reseed_env(env, seed)
	torch.manual_seed(seed)
	eps, recs = [], []
	for _ in range(n):
		m, rec = run_ep(actor, env, domain, eval_mode, frozen)
		eps.append(m)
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
	res, t_all = dict(cell=a.cell, seed=s, args=vars(a), K=K, M=M), time.time()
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
		t0 = time.time()
		eps2, d2 = run_set(actor, env, sh, domain, cond, a.r_eps, False, 2000 + s, frozen=agent0 if arm == 'GRD' else None)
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


def cmd_summarize(a):
	L, S = ['# 설계 20 결과 요약 (자동 생성, `d20.py summarize`)\n'], {}
	fmt = lambda iv: f'{iv["mean"]:+.1f} [{iv["t"][0]:+.1f}, {iv["t"][1]:+.1f}]'
	fmt3 = lambda iv: f'{iv["mean"]:+.3f} [{iv["t"][0]:+.3f}, {iv["t"][1]:+.3f}]'
	L.append('팔은 둘째 수집 라운드(5 에피소드)를 누가 모았는가다. 배치는 모두 합의 planner다. 구간은 seed 단위 t 구간 95 %다.\n')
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
		C = S[cell] = dict(n_seeds=n)
		L.append(f'\n## {SHORT[cell]} (seed {n}개)\n')
		L.append('| 팔 | 배치 return | 넘어짐 사건 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return | 둘째 라운드 수집 return (넘어져 있는 시간) | oracle 이득 실현 비율 |')
		L.append('|---|---|---|---|---|---|---|')
		gap = (np.mean([o for o in ora if o is not None]) - dep['PRE'].mean()) if all(o is not None for o in ora) else float('nan')
		C['ora'] = float(np.mean(ora)) if all(o is not None for o in ora) else None
		for arm in ['PRE'] + ARMS:
			q = lambda k: float(np.mean([ev(r, arm, 'shift', k) for r in runs]))
			c2 = '–' if arm == 'PRE' else f'{col[arm].mean():.0f} ({colf[arm].mean():.2f})'
			ratio = (dep[arm].mean() - dep['PRE'].mean()) / gap if np.isfinite(gap) and gap > 0 else float('nan')
			C.setdefault('ratio', {})[arm] = float(ratio)
			L.append(f'| {NAME[arm]} | {dep[arm].mean():.0f} | {q("falls"):.1f} / {q("fallen_frac"):.2f} | {q("smooth"):.2f} / {q("effort"):.2f} / {q("angvel_rms"):.2f} | '
					 f'{nom[arm].mean():.0f} | {c2} | {ratio:.2f} |')
		if C['ora'] is not None:
			L.append(f'| {NAME["ORA"]} (분모, seed당 2 에피소드) | {C["ora"]:.0f} | – | – | – | – | 1 |')
		T = C['tests'] = {}
		T['harm'] = interval(dep['GRD'] - dep['PRE'])
		T['J1'] = interval(dep['GRD'] - dep['CTRL'])
		T['adp_gain'] = interval(dep['ADP'] - dep['CTRL'])
		T['J2'] = interval(dep['GRD'] - 0.5 * (dep['ADP'] + dep['CTRL']))
		T['J3r'] = interval(col['GRD'] - col['CTRL'])
		T['J3f'] = interval(colf['GRD'] - colf['CTRL'])
		T['vs_adp_r'] = interval(col['GRD'] - col['ADP'])
		T['vs_adp_f'] = interval(colf['GRD'] - colf['ADP'])
		v = {k: verdict(T[k], m) for k, m in (('harm', MARGIN), ('J1', 0.0), ('adp_gain', 0.0), ('J2', 0.0), ('J3r', MARGIN))}
		lo, hi = T['J3f']['t']
		v['J3f'] = '통과' if hi < FALL_MARGIN else ('실패' if lo > FALL_MARGIN else '미결')
		j2 = v['J2'] if v['adp_gain'] == '통과' else '판정 불가 (적응 수집의 이득이 서지 않음)'
		j3 = '통과' if v['J3r'] == '통과' and v['J3f'] == '통과' else ('실패' if '실패' in (v['J3r'], v['J3f']) else '미결')
		cond_v = '통과' if (v['J1'], j2, j3) == ('통과', '통과', '통과') else ('판정 불가' if j2.startswith('판정 불가') else
																			   ('실패' if '실패' in (v['J1'], j2, j3) else '미결'))
		C['verdicts'] = dict(J1=v['J1'], J2=j2, J3=j3, J3r=v['J3r'], J3f=v['J3f'], harm=v['harm'], condition=cond_v)
		L.append('\n| 판정 | 비교 | 한계 | seed 단위 평균 [t 구간 95 %] | 결과 |')
		L.append('|---|---|---|---|---|')
		L.append(f'| J1 이득 | 지키는 적응 수집 − 대조 수집 (배치 return) | 0 | {fmt(T["J1"])} | {v["J1"]} |')
		L.append(f'| (전제) | 적응 수집 − 대조 수집 (배치 return) | 0 | {fmt(T["adp_gain"])} | {v["adp_gain"]} |')
		L.append(f'| J2 이득 보존 | 지키는 적응 수집 − (적응 수집 + 대조 수집)/2 | 0 | {fmt(T["J2"])} | {j2} |')
		L.append(f'| J3 비용 (return) | 수집 return: 지키는 적응 수집 − 대조 수집 | {MARGIN:.0f} | {fmt(T["J3r"])} | {v["J3r"]} |')
		L.append(f'| J3 비용 (넘어짐) | 수집 중 넘어져 있는 시간: 지키는 적응 수집 − 대조 수집 | +{FALL_MARGIN} 미만 | {fmt3(T["J3f"])} | {v["J3f"]} |')
		L.append(f'| (보고) 해 없음 | 지키는 적응 수집 − 적응 없음 (배치 return) | {MARGIN:.0f} | {fmt(T["harm"])} | {v["harm"]} |')
		L.append(f'| (보고) | 수집 return: 지키는 − 지키지 않는 적응 수집 | – | {fmt(T["vs_adp_r"])} | – |')
		L.append(f'| (보고) | 수집 중 넘어져 있는 시간: 지키는 − 지키지 않는 적응 수집 | – | {fmt3(T["vs_adp_f"])} | – |')
		L.append(f'\n**조건 판정: {cond_v}**')
		keep = {arm: float(nom[arm].mean() / nom['PRE'].mean()) for arm in ARMS}
		L.append('\n보존(평소 조건 return / 적응 없음의 평소 조건 return): ' + ', '.join(f'{NAME[arm]} {keep[arm]:.2f}' for arm in ARMS) + '.')
		tks = [t for r in runs for e in r['GRD']['round2']['episodes'] for t in e['tk'] if e['T'] - t[0] >= 50 + M]
		ok = [t for t in tks if t[2] is not None and t[2] <= 50 + M]
		C['getup'] = dict(takeovers=len(tks), success=(len(ok) / len(tks)) if tks else float('nan'),
						  frozen_frac=float(np.mean([r['GRD']['round2']['summary']['frozen_frac'] for r in runs])))
		L.append(f'지키는 수집의 넘겨받기: {len(tks)}번(끝이 50 + m 스텝 이상 남은 것), 50 + m 스텝 안에 돌려주기까지 간 비율 {C["getup"]["success"]:.2f}, '
				 f'얼린 agent가 움직인 스텝 비율 {C["getup"]["frozen_frac"]:.3f}.')
		L.append('\n기전: 이 seed의 평가 에피소드를 모두 모은 데이터(어느 모델도 학습에 쓰지 않음)에서 공식 consistency loss, 첫 라운드 모델 = 1.\n')
		L.append('| 모델 | 모든 구간 | 넘어진 상태에서 시작하는 구간 |')
		L.append('|---|---|---|')
		for name in ['PRE', 'M1'] + ARMS:
			ra = np.mean([r['error'][name]['all'] / r['error']['M1']['all'] for r in runs])
			rf = np.nanmean([r['error'][name]['fallen'] / r['error']['M1']['fallen'] for r in runs])
			C.setdefault('error', {})[name] = dict(all=float(ra), fallen=float(rf))
			L.append(f'| {NAME.get(name, "첫 라운드 모델") if name != "PRE" else "사전학습"} | {ra:.2f} | {rf:.2f} |')
		if cell == 'quadruped-run__motor_0.35':
			L.append(f'\n설계 07과의 비교(적응 없음 대비 배치 return): 대조 수집 {dep["CTRL"].mean() - dep["PRE"].mean():+.1f} (설계 07 {D07["CTRL"]:+.1f}), '
					 f'적응 수집 {dep["ADP"].mean() - dep["PRE"].mean():+.1f} ({D07["ADP"]:+.1f}), 적응 − 대조 {T["adp_gain"]["mean"]:+.1f} ({D07["ADP-CTRL"]:+.1f}).')
	cv = {c: S[c]['verdicts']['condition'] for c in CELLS if c in S}
	if len(cv) == len(CELLS):
		ins = [c for c in CELLS if c != MAIN_OUT]
		claim = cv[MAIN_OUT] == '통과' and any(cv[c] == '통과' for c in ins)
		S['primary'] = dict(conditions=cv, claim=claim)
		L.append('\n## 주 판정\n')
		for c in CELLS:
			L.append(f'- {SHORT[c]}: **{cv[c]}**')
		L.append(f'- 주장(다리 조건 통과 + 파라미터 안 조건 하나 이상 통과): **{"성립" if claim else "성립하지 않음"}**')
		ext = [SHORT[c] for c in CELLS if cv[c] == '미결' and S[c]['n_seeds'] <= 16]
		if ext:
			L.append(f'- 연장 규칙(§6): {", ".join(ext)}에 seed 17–32를 한 번 추가한다.')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['run', 'exact', 'cheetah', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--r_eps', type=int, default=R_EPS, help='smoke tests only')
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS, help='smoke tests only')
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS, help='smoke tests only')
	ap.add_argument('--ft_steps', type=int, default=FT_STEPS, help='smoke tests only')
	ap.add_argument('--workers', type=int, default=44)
	ap.add_argument('--eps', type=int, default=2)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--res_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'd20'))
	a = ap.parse_args()
	dict(run=cmd_run, exact=cmd_exact, cheetah=cmd_cheetah, summarize=cmd_summarize)[a.cmd](a)
