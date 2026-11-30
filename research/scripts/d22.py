"""Design 22 (research/docs/design22_counterfactual_upper_bound_ko.md): a second upper bound, measured, not a method gate.

Does the frozen-encoder latent dynamics reach the exact-dynamics gain when its fine-tuning data contain abundant counterfactual
actions from the TRUE shifted physics? Same 10 real episodes as design 21 (d21/<cell>/sXX/data.npz); the simulation half of the
design 02 sim-mix fine-tuning is either the usual nominal-simulation set or 20 episodes generated in the true shifted simulator.
  NOM10k   real + nominal sim (the current method's data), 10,000 updates
  AUG2k    real + true-shift sim counterfactual data, 2,000 updates (the current method's update count)
  AUG10k   real + true-shift sim counterfactual data, 10,000 updates
  BASE     the current method (real + nominal sim, 2,000 updates): taken from design 21 (same data, same seeds, same evaluation seeds)
Counterfactual data (20 episodes, env seed 5000 + s, true shifted condition): the pretrained planner with exploration noise; in 10 of
the 20 episodes every 50 steps a 10-step burst of uniformly random actions replaces the planner's action (counterfactual actions and
fallen postures). The amount equals the nominal simulation set the current method mixes in (d02.N_SIM = 20 episodes).
Deployment: consensus (sim model vs adapted), no noise, 20 shifted + 5 nominal episodes, seed 3000 + s (as designs 20 and 21).
Error: consistency loss on this seed's pooled evaluation episodes, all windows and fallen-start windows.

Commands (gpu4: td4.sh; gpu1: td.sh):  run --cell C --seed S   |   summarize
"""
import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import torch

from d01 import cell_parts, domain_of, dump, reseed_env
from d02 import load_sim
from d06 import ConAgent
from d07 import finetune_mix, fresh, interval, verdict
from d16 import make16
from d20 import denom, run_set, summ
from d21 import window_error

OUT = '/mnt/newssd/cjkim/td/d22'
D21 = '/mnt/newssd/cjkim/td/d21'
CELLS = ['quadruped-run__leg_0', 'quadruped-run__motor_0.35', 'walker-run__friction_0.15']
SHORT = {'quadruped-run__leg_0': 'quadruped 다리 하나 끊김', 'quadruped-run__motor_0.35': 'quadruped 모터', 'walker-run__friction_0.15': 'walker 마찰'}
SEEDS = range(1, 9)
ARMS = ['NOM10k', 'AUG2k', 'AUG10k']
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (평소 sim, 2,000)', 'NOM10k': '평소 sim, 10,000', 'AUG2k': '진짜 조건 sim 반사실, 2,000',
		'AUG10k': '진짜 조건 sim 반사실, 10,000', 'ORA': '정확한 dynamics 합의'}
N_GEN, BURST_EVERY, BURST_LEN = 20, 50, 10


@torch.no_grad()
def gen_ep(agent, env, burst, rng):
	obs, done, t = env.reset(), False, 0
	rec = dict(obs=[obs.numpy()], act=[], rew=[])
	new = True
	while not done:
		a = agent.act(obs, t0=new, eval_mode=False)
		new = False
		if burst and t % BURST_EVERY < BURST_LEN and t >= BURST_EVERY:
			a = torch.as_tensor(rng.uniform(-1, 1, a.shape), dtype=a.dtype)
			new = t % BURST_EVERY == BURST_LEN - 1                           # the planner restarts its warm start after a burst
		obs, r, done, _ = env.step(a)
		t += 1
		rec['obs'].append(obs.numpy())
		rec['act'].append(a.numpy())
		rec['rew'].append(float(r))
	return {k: np.asarray(v, np.float32) for k, v in rec.items()}


def cmd_run(a):
	task, cond = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/{a.cell}/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	src = f'{a.d21_root}/{a.cell}/s{s:02d}/data.npz'
	while not os.path.exists(src):                                         # design 21 may still be running this seed
		time.sleep(120)
	os.makedirs(folder, exist_ok=True)
	cfg, env, agent0, sh = make16(task)
	domain = domain_of(task)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	for p in dyn0.parameters():
		p.requires_grad_(False)
	nominal = load_sim(task)
	d = np.load(src)
	data = {k: d[k] for k in ('obs', 'act', 'rew')}
	res, t_all = dict(cell=a.cell, seed=s, args=vars(a)), time.time()

	# counterfactual data in the true shifted simulator
	t0 = time.time()
	sh.set(cond)
	reseed_env(env, 5000 + s)
	torch.manual_seed(5000 + s)
	rng = np.random.RandomState(5000 + s)
	eps = [gen_ep(agent0, env, i >= a.n_gen // 2, rng) for i in range(a.n_gen)]
	aug = {k: np.stack([e[k] for e in eps]) for k in ('obs', 'act', 'rew')}
	res['gen'] = dict(ret=float(aug['rew'].sum(1).mean()), seconds=time.time() - t0)
	np.savez_compressed(f'{folder}/aug.npz', **aug)
	print(a.cell, s, 'generated', res['gen'], flush=True)

	fits = {'NOM10k': (nominal, a.long_steps), 'AUG2k': (aug, a.ft_steps), 'AUG10k': (aug, a.long_steps)}
	recs = {}
	for arm in ARMS:
		simd, steps = fits[arm]
		t0 = time.time()
		m, log = finetune_mix(cfg, data, simd, s, steps)
		torch.save(m.model._dynamics.state_dict(), f'{folder}/{arm}_dyn.pt')
		con = ConAgent(m, dyn0)
		out = {}
		for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
			ev, rec = run_set(con, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
			out[c] = dict(summary=summ(ev), episodes=ev)
			if c == 'shift':
				recs[arm] = rec
			print(a.cell, s, arm, c, {k: round(v, 2) for k, v in out[c]['summary'].items()}, flush=True)
		res[arm] = dict(eval=out, fit=log[-1] if log else None, seconds=time.time() - t0)
		dump(f'{folder}/partial.json', res)
		res[arm]['_model'] = m

	obs = np.concatenate([recs[k]['obs'] for k in ARMS], 0)
	act = np.concatenate([recs[k]['act'] for k in ARMS], 0)
	fl = np.concatenate([recs[k]['fallen'] for k in ARMS], 0)
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)
	res['error'] = {}
	for arm in ARMS:
		m = res[arm].pop('_model')
		res['error'][arm] = window_error(m.model, m.model._dynamics, None, cfg, obs, act, start)
	base = fresh(cfg)
	base.model._dynamics.load_state_dict(torch.load(f'{a.d21_root}/{a.cell}/s{s:02d}/models.pt', map_location='cuda')['BASE'])
	res['error']['BASE'] = window_error(base.model, base.model._dynamics, None, cfg, obs, act, start)
	res['error']['PRE'] = window_error(agent0.model, dyn0, None, cfg, obs, act, start)
	print(a.cell, s, 'error', {k: (round(v['all'], 5), round(v['fallen'], 5)) for k, v in res['error'].items()}, flush=True)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)
	print(a.cell, s, 'done', f'{res["seconds"]:.0f}s', flush=True)


def primary_arm(d21_res):
	"""§3 rule, fixed before any result: the 10,000-update arm is primary if design 21 §4.1's sim-mix 10,000-update refit has a
	mean all-window error ratio <= 0.95 over the conditions it was run on; otherwise the 2,000-update arm."""
	f = f'{d21_res}/summary.json'
	if not os.path.exists(f):
		return None, 'design 21 summary missing'
	S = json.load(open(f))
	r = [S[c]['alt_MIX10k']['all'] for c in S if isinstance(S[c], dict) and 'alt_MIX10k' in S[c]]
	if not r:
		return None, 'design 21 §4.1 not available'
	return ('AUG10k' if np.mean(r) <= 0.95 else 'AUG2k'), f'design 21 §4.1 sim-mix 10,000 mean ratio {np.mean(r):.3f} over {len(r)} conditions'


def cmd_summarize(a):
	L, S = ['# 설계 22 결과 요약 (자동 생성, `d22.py summarize`)\n'], {}
	fmt = lambda iv: f'{iv["mean"]:+.1f} [{iv["t"][0]:+.1f}, {iv["t"][1]:+.1f}]'
	prim, why = primary_arm(a.d21_res)
	S['primary'], S['primary_why'] = prim, why
	L.append(f'주 팔: **{NAME.get(prim, prim)}** ({why}). 구간은 seed 단위 t 구간 97.5 %다. 지금 방법과 적응 없음은 설계 21의 같은 seed 값이다.\n')
	reach = 0
	for cell in CELLS:
		runs = []
		for f in sorted(glob.glob(f'{a.out_root}/{cell}/s*/done.json')):
			r = json.load(open(f))
			r21 = json.load(open(f'{a.d21_root}/{cell}/s{r["seed"]:02d}/done.json'))
			runs.append((r, r21))
		if not runs:
			continue
		ev = lambda e, c: float(np.mean([x['ret'] for x in e[c]['episodes']]))
		dep = {arm: np.array([ev(r[arm]['eval'], 'shift') for r, _ in runs]) for arm in ARMS}
		dep['BASE'] = np.array([ev(r21['BASE'], 'shift') for _, r21 in runs])
		dep['PRE'] = np.array([ev(r21['PRE'], 'shift') for _, r21 in runs])
		nom = {arm: np.array([ev(r[arm]['eval'], 'nominal') for r, _ in runs]) for arm in ARMS}
		nom['BASE'] = np.array([ev(r21['BASE'], 'nominal') for _, r21 in runs])
		nom['PRE'] = np.array([ev(r21['PRE'], 'nominal') for _, r21 in runs])
		ora = [denom(cell, r['seed']) for r, _ in runs]
		have = all(o is not None for o in ora)
		C = S[cell] = dict(n=len(runs))
		L.append(f'\n## {SHORT[cell]} (seed {len(runs)}개)\n')
		L.append('| 팔 | 배치 return | − 지금 방법 [97.5 %] | 넘어짐 사건 / 넘어져 있는 시간 | 평소 조건 return | 오차 (지금 방법 = 1, 모든 구간 / 넘어진 구간) |')
		L.append('|---|---|---|---|---|---|')
		for arm in ['PRE', 'BASE'] + ARMS:
			if arm in ARMS:
				q = lambda k: float(np.mean([np.mean([x[k] for x in r[arm]['eval']['shift']['episodes']]) for r, _ in runs]))
				er = [r['error'][arm]['all'] / r['error']['BASE']['all'] for r, _ in runs]
				ef = [r['error'][arm]['fallen'] / r['error']['BASE']['fallen'] for r, _ in runs]
				fl, err = f'{q("falls"):.1f} / {q("fallen_frac"):.2f}', f'{np.mean(er):.2f} / {np.nanmean(ef):.2f}'
				dif = fmt(interval(dep[arm] - dep['BASE']))
				C[arm] = dict(ret=float(dep[arm].mean()), diff=interval(dep[arm] - dep['BASE']), err_all=float(np.mean(er)), err_fallen=float(np.nanmean(ef)))
			else:
				fl, err, dif = '–', '–', '–'
			L.append(f'| {NAME[arm]} | {dep[arm].mean():.0f} | {dif} | {fl} | {nom[arm].mean():.0f} | {err} |')
		if have:
			ora = np.array(ora)
			L.append(f'| {NAME["ORA"]} (설계 20, seed당 2 에피소드) | {ora.mean():.0f} | {fmt(interval(ora - dep["BASE"]))} | – | – | – |')
			if prim:
				gap = ora - dep['BASE']
				gain = dep[prim] - dep['BASE']
				frac = float(gain.mean() / gap.mean())
				iv = interval(gain)
				ok = bool(frac >= 0.5 and iv['t'][0] > 0)
				reach += int(ok)
				C['reach'] = dict(frac=frac, lower=iv['t'][0], ok=ok)
				L.append(f'\n주 팔이 닫은 여지: (주 팔 − 지금 방법) / (정확한 dynamics 합의 − 지금 방법) = {frac:.2f}, 아래 끝 {iv["t"][0]:+.1f} → **{"닿음" if ok else "닿지 않음"}** (기준: 0.5 이상, 아래 끝 > 0)')
		d_aug = interval(dep['AUG10k'] - dep['NOM10k'])
		C['AUG10k-NOM10k'] = d_aug
		L.append(f'같은 절차(10,000 update)에서 데이터만 바꾼 효과: 진짜 조건 sim 반사실 − 평소 sim = {fmt(d_aug)}')
	if prim:
		S['verdict'] = '닿음' if reach >= 2 else '닿지 않음'
		L.append(f'\n## 측정 판정\n\n- 여지의 절반 이상을 닫은 조건 {reach} / {len(CELLS)} → **{S["verdict"]}** (기준: 둘 이상)')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['run', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--n_gen', type=int, default=N_GEN)
	ap.add_argument('--ft_steps', type=int, default=2000)
	ap.add_argument('--long_steps', type=int, default=10_000)
	ap.add_argument('--eval_eps', type=int, default=20, help='smoke tests only')
	ap.add_argument('--nom_eps', type=int, default=5, help='smoke tests only')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d21_root', default=D21)
	ap.add_argument('--d21_res', default=D21 + '/res')
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	dict(run=cmd_run, summarize=cmd_summarize)[a.cmd](a)
