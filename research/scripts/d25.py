"""Design 25 (research/docs/design25_latent_gate_closed_loop_ko.md): closed-loop test of the online gate for the structural model.

One process = one (cell, seed), seeds 33-48 (never used by designs 21 or 24). Data and models exactly as design 21's final fit (no SEL):
  collect   10 episodes with the un-adapted planner, exploration noise on (round 1 seed 1000 + s, round 2 seed 2000 + s)
  BASE      the current method (d07.finetune_mix, dynamics only, 2,000 updates)
  AB        design 21's actuation adapter (fitted on the frozen pretrained dynamics) in front of the sim-mix fine-tuned dynamics
Arms, all deployed with the consensus planner except PRE (20 shifted + 5 nominal episodes, seed 3000 + s, no exploration noise):
  PRE       un-adapted planner
  BASE      consensus, adapted member = BASE                                     (d06.ConAgent, as design 21)
  AB        consensus, adapted member = AB with the adapter, always on            (d21.AdpCon, as design 21)
  GATE      consensus whose adapted member is AB when the gate is on and BASE when it is off
Gate (fixed, not tuned): after each new observation o_t, the window starting at t - 3 is complete; its three-step latent prediction error
  (official consistency form: mean over k of rho^k * mse(d(z_k, e_k), h(o_{t-3+k+1}))) is computed for BASE (raw actions) and for AB
  (adapter, previous action a_{t-4}, zero before the episode start). The gate is on when the last K = 50 complete windows exist and
  AB's mean error over them is below BASE's. It is off before that. Windows never cross episodes. Switching swaps the dynamics module
  used by the planner (scoring and policy-prior rollouts); the MPPI warm start is kept.

Commands:  run --cell C --seed S   |   summarize
Smoke tests must pass --out_root (another folder) and may shorten with --r_eps / --eval_eps / --nom_eps / --ft_steps.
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

from d01 import cell_parts, domain_of, dump
from d02 import load_sim
from d06 import ConAgent, consensus, plan_value
from d07 import finetune_mix, fresh, interval, verdict
from d16 import make16
from d20 import run_set, summ
from d21 import AdpCon, fit_adapter, fit_residual

OUT = '/mnt/newssd/cjkim/td/d25'
CELLS = ['walker-run__delay_1', 'walker-run__mass_1.5']
SHORT = {'walker-run__delay_1': 'walker 행동 지연 1 (모듈이 표현하는 변화)', 'walker-run__mass_1.5': 'walker 몸통 질량 1.5배 (모듈이 표현하지 못하는 변화)'}
ARMS = ['PRE', 'BASE', 'AB', 'GATE']
NAME = {'PRE': '적응 없음', 'BASE': '지금 방법 (latent dynamics 적응)', 'AB': '모듈 + 적응, 늘 켬', 'GATE': '모듈 + 적응, 켜기 판단'}
R_EPS, EVAL_EPS, NOM_EPS, FT_STEPS = 5, 20, 5, 2000
H, K = 3, 50
FRAC = 0.7                                                                # J1: share of the ungated gain that the gate must keep
MARGIN, V0_RATIO = -25.0, 0.9


class GatedCon(AdpCon):
	"""Consensus planner whose adapted member is switched between BASE and AB by the online latent-error gate."""

	def __init__(self, agent, dyn0, adp, dyn_base, dyn_ab):
		super().__init__(agent, dyn0, adp)
		self.dyn_base, self.dyn_ab = dyn_base, dyn_ab
		self.on, self.episodes = False, []
		agent.model._dynamics = dyn_base

	@torch.no_grad()
	def _est(self, z, actions, task):
		js = plan_value(self.agent, z, actions, self.dyn0).nan_to_num(0)
		jx = (self._value(z, actions) if self.on else plan_value(self.agent, z, actions, self.dyn_base)).nan_to_num(0)
		value, _, _ = consensus(js, jx)
		return value

	@torch.no_grad()
	def _err(self, dyn, adp, zs, acts, prev):
		rho = self.agent.cfg.rho
		z, tot = zs[:1], 0.0
		for k in range(H):
			a = acts[k:k + 1]
			z = dyn(torch.cat([z, a if adp is None else adp(a, prev)], dim=-1))
			tot = tot + rho ** k * F.mse_loss(z, zs[k + 1:k + 2])
			prev = a
		return float(tot) / H

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False):
		dev = 'cuda'
		if t0 or self.prev is None:
			self.prev = torch.zeros(1, self.agent.cfg.action_dim, device=dev)
			self.zh, self.ah = [], []
			self.q_ab, self.q_b = collections.deque(maxlen=K), collections.deque(maxlen=K)
			self.episodes.append([])
		self.zh.append(self.agent.model.encode(obs.to(dev, non_blocking=True).float().unsqueeze(0), None)[0])
		t = len(self.zh) - 1
		if t >= H:
			j = t - H
			zs = torch.stack(self.zh[j:j + H + 1])
			acts = torch.stack(self.ah[j:j + H])
			prev = (self.ah[j - 1] if j > 0 else torch.zeros_like(self.ah[0])).unsqueeze(0)
			self.q_ab.append(self._err(self.dyn_ab, self.adp, zs, acts, prev))
			self.q_b.append(self._err(self.dyn_base, None, zs, acts, prev))
		self.on = len(self.q_ab) == K and float(np.mean(self.q_ab)) < float(np.mean(self.q_b))
		self.agent.model._dynamics = self.dyn_ab if self.on else self.dyn_base
		a = self.agent.act(obs, t0=t0, eval_mode=eval_mode)
		self.prev = a.to(dev).reshape(1, -1).float()
		self.ah.append(self.prev[0])
		self.episodes[-1].append(bool(self.on))
		return a


def gate_stats(flags):
	"""Per-episode on-fraction over the steps where the gate can be on (t >= K + H - 1) and over all steps, and switch counts."""
	out = []
	for f in flags:
		f = np.asarray(f, bool)
		out.append(dict(on=float(f[K + H - 1:].mean()) if len(f) > K + H - 1 else float('nan'), on_all=float(f.mean()),
						switches=int(np.abs(np.diff(f.astype(int))).sum())))
	return out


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
	res['collect'] = dict(round1=summ(eps1), round2=summ(eps2))

	base, _ = finetune_mix(cfg, data, sim, s, a.ft_steps)
	adp, _ = fit_adapter(cfg, agent0.model, dyn0, data, s, a.ft_steps)
	ab, _ = fit_residual(cfg, data, sim, adp, s, a.ft_steps)
	res['adapter'] = adp.values()
	torch.save(dict(adapter=adp.state_dict(), BASE=base.model._dynamics.state_dict(), AB=ab.model._dynamics.state_dict()), f'{folder}/models.pt')
	for m_ in (base, ab):
		for p in m_.model._dynamics.parameters():
			p.requires_grad_(False)

	def evaluate(actor, tag):
		out = {}
		for c, n in (('shift', a.eval_eps), ('nominal', a.nom_eps)):
			t0 = time.time()
			if isinstance(actor, GatedCon):
				actor.episodes = []
			eps, _ = run_set(actor, env, sh, domain, cond if c == 'shift' else 'nominal', n, True, 3000 + s)
			out[c] = dict(summary=summ(eps), episodes=eps, seconds=time.time() - t0)
			if isinstance(actor, GatedCon):
				g = gate_stats(actor.episodes)
				out[c]['gate'] = g
				out[c]['gate_mean'] = {k: float(np.nanmean([x[k] for x in g])) for k in ('on', 'on_all', 'switches')}
				np.savez_compressed(f'{folder}/gate_{c}.npz', **{f'ep{i}': np.asarray(f, bool) for i, f in enumerate(actor.episodes)})
			print(a.cell, s, tag, c, {k: round(v, 2) for k, v in out[c]['summary'].items()}, out[c].get('gate_mean', ''),
				  f'{out[c]["seconds"]:.0f}s', flush=True)
		return out

	res['PRE'] = evaluate(agent0, 'PRE')
	dump(f'{folder}/partial.json', res)
	res['BASE'] = evaluate(ConAgent(base, dyn0), 'BASE')
	dump(f'{folder}/partial.json', res)
	res['AB'] = evaluate(AdpCon(ab, dyn0, adp), 'AB')
	dump(f'{folder}/partial.json', res)
	g_agent = fresh(cfg)
	res['GATE'] = evaluate(GatedCon(g_agent, dyn0, adp, base.model._dynamics, ab.model._dynamics), 'GATE')
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)
	print(a.cell, s, 'done', f'{res["seconds"]:.0f}s', flush=True)


# ----------------------------------------------------------------------------- summary (registered analysis, design 25 §5)

def cmd_summarize(a):
	L, S = ['# 설계 25 결과 요약 (자동 생성, `d25.py summarize`)\n'], {}
	L.append('배치는 적응 없음을 빼고 모두 합의 planner다. 구간은 seed 단위 t 구간 97.5 %다. seed 33–48(설계 21, 24에 쓰지 않음).\n')
	fmt = lambda iv: f'{iv["mean"]:+.1f} [{iv["t"][0]:+.1f}, {iv["t"][1]:+.1f}]'
	for cell in CELLS:
		runs = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/{cell}/s*/done.json'))]
		if not runs:
			continue
		C = S[cell] = dict(n=len(runs))
		R = {k: np.array([r[k]['shift']['summary']['ret'] for r in runs]) for k in ARMS}
		N = {k: np.array([r[k]['nominal']['summary']['ret'] for r in runs]) for k in ARMS}
		L.append(f'\n## {SHORT[cell]} (seed {len(runs)}개)\n')
		L.append('| 팔 | 배치 return | − 적응 없음 | 넘어짐 사건 / 넘어져 있는 시간 | 부드러움 / 노력 / 흔들림 | 평소 조건 return (적응 없음 대비) |')
		L.append('|---|---|---|---|---|---|')
		for k in ARMS:
			sm = lambda f, c='shift': float(np.mean([r[k][c]['summary'][f] for r in runs]))
			L.append(f'| {NAME[k]} | {R[k].mean():.0f} | {R[k].mean() - R["PRE"].mean():+.1f} | {sm("falls"):.1f} / {sm("fallen_frac"):.2f} | '
					 f'{sm("smooth"):.2f} / {sm("effort"):.2f} / {sm("angvel_rms"):.2f} | {N[k].mean():.0f} ({N[k].mean() / N["PRE"].mean():.2f}) |')
		gs = {c: interval(np.array([r['GATE'][c]['gate_mean']['on'] for r in runs])) for c in ('shift', 'nominal')}
		sw = {c: float(np.mean([r['GATE'][c]['gate_mean']['switches'] for r in runs])) for c in ('shift', 'nominal')}
		C['gate'] = dict(on=gs, switches=sw)
		L.append('\n| 켜기 판단 | 바뀐 조건 | 평소 조건 |')
		L.append('|---|---|---|')
		L.append(f'| 켜진 비율 (켤 수 있는 스텝, seed 평균 [97.5 %]) | {gs["shift"]["mean"]:.2f} [{gs["shift"]["t"][0]:.2f}, {gs["shift"]["t"][1]:.2f}] | '
				 f'{gs["nominal"]["mean"]:.2f} [{gs["nominal"]["t"][0]:.2f}, {gs["nominal"]["t"][1]:.2f}] |')
		L.append(f'| 에피소드당 바꾼 횟수 | {sw["shift"]:.1f} | {sw["nominal"]:.1f} |')
		C['retention'] = float(N['GATE'].mean() / N['PRE'].mean())
		C['retention_AB'] = float(N['AB'].mean() / N['PRE'].mean())
		C['J2'] = '만족' if C['retention'] >= V0_RATIO else '불만족'
		cmp = {'GATE-PRE': R['GATE'] - R['PRE'], 'GATE-BASE': R['GATE'] - R['BASE'], 'AB-BASE': R['AB'] - R['BASE'],
			   'GATE-AB': R['GATE'] - R['AB'], 'BASE-PRE': R['BASE'] - R['PRE'], 'J1': (R['GATE'] - R['BASE']) - FRAC * (R['AB'] - R['BASE'])}
		C['cmp'] = {k: interval(v) for k, v in cmp.items()}
		gain_ab = R['AB'].mean() - R['BASE'].mean()
		C['kept'] = float((R['GATE'].mean() - R['BASE'].mean()) / gain_ab) if abs(gain_ab) > 1e-9 else float('nan')
		L.append('\n| 비교 (배치 return) | seed 단위 평균 [t 구간 97.5 %] |')
		L.append('|---|---|')
		for k, lab in (('GATE-BASE', '켜기 판단 − 지금 방법'), ('AB-BASE', '늘 켬 − 지금 방법'), ('GATE-AB', '켜기 판단 − 늘 켬'),
					   ('GATE-PRE', '켜기 판단 − 적응 없음'), ('BASE-PRE', '지금 방법 − 적응 없음'), ('J1', f'(켜기 판단 − 지금 방법) − {FRAC} × (늘 켬 − 지금 방법)')):
			L.append(f'| {lab} | {fmt(C["cmp"][k])} |')
		L.append(f'\n늘 켠 이득 중 켜기 판단이 지킨 비율 (seed 평균의 비): {C["kept"]:.2f}. 평소 조건 보존: 켜기 판단 {C["retention"]:.2f}, 늘 켬 {C["retention_AB"]:.2f}.')
		if cell == 'walker-run__delay_1':
			C['J1'] = verdict(C['cmp']['J1'], 0.0)
		else:
			v = [verdict(C['cmp'][k], MARGIN) for k in ('GATE-PRE', 'GATE-BASE')]
			C['J3'] = '통과' if all(x == '통과' for x in v) else ('실패' if '실패' in v else '미결')
	L.append('\n## 판정\n')
	d, m = S.get('walker-run__delay_1'), S.get('walker-run__mass_1.5')
	if d:
		L.append(f'- J1 지연 이득: (켜기 판단 − 지금 방법) − 0.7 × (늘 켬 − 지금 방법) = {fmt(d["cmp"]["J1"])} → **{d["J1"]}** (아래 끝 > 0이면 통과)')
		L.append(f'- J2 평소 조건 보존 (지연 모델): {d["retention"]:.2f} → **{d["J2"]}** (0.9 이상)')
	if m:
		L.append(f'- J2 평소 조건 보존 (질량 모델): {m["retention"]:.2f} → **{m["J2"]}** (0.9 이상)')
		L.append(f'- J3 질량 해 없음: 켜기 판단 − 적응 없음 {fmt(m["cmp"]["GATE-PRE"])}, 켜기 판단 − 지금 방법 {fmt(m["cmp"]["GATE-BASE"])} → **{m["J3"]}** (둘 다 아래 끝 > −25)')
	if d and m:
		ok = d['J1'] == '통과' and d['J2'] == '만족' and m['J2'] == '만족' and m['J3'] == '통과'
		S['verdict'] = 'H1 예비 지지' if ok else 'H1 예비 지지 안 함'
		L.append(f'- 종합: **{S["verdict"]}** (J1 통과, J2 둘 다 만족, J3 통과일 때만 지지)')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['run', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=33)
	ap.add_argument('--r_eps', type=int, default=R_EPS, help='smoke tests only')
	ap.add_argument('--eval_eps', type=int, default=EVAL_EPS, help='smoke tests only')
	ap.add_argument('--nom_eps', type=int, default=NOM_EPS, help='smoke tests only')
	ap.add_argument('--ft_steps', type=int, default=FT_STEPS, help='smoke tests only')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--res_dir', default=None)
	a = ap.parse_args()
	if a.res_dir is None:
		a.res_dir = f'{a.out_root}/res'
	dict(run=cmd_run, summarize=cmd_summarize)[a.cmd](a)
