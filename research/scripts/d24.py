"""Design 24 (research/docs/design24_plan_score_criterion_ko.md): offline test of a decision-aware criterion, no new adaptation.

Plan-score error of a candidate adapted model on logged windows (o_t, a_t, a_{t+1}, a_{t+2}, r_t..r_{t+2}, o_{t+3}):
  predicted  S_c = sum_k gamma^k R(z_k, e_k) + gamma^3 Q(z_3, e(pi(z_3)))      z_0 = h(o_t), z_{k+1} = d_c(z_k, e_k), e = adapter or identity
  realized   S*  = sum_k gamma^k r_{t+k}   + gamma^3 Q(h(o_{t+3}), pi(h(o_{t+3})))   (frozen pretrained heads, same for every candidate)
  error      |S_c - S*| per window
Candidates per seed: design 21's final models (BASE, A = adapter + pretrained dynamics, AB = adapter + fine-tuned dynamics; models.pt).
Part S (selection signal): on this seed's rec_PRE.npz (20 shifted episodes of the unadapted planner; no model trained on them), compare
  the plan-score error with the latent consistency loss (the criterion design 21 selected by) as predictors of the deployment return
  of each candidate (design 21 done.json).
Part G (online gate): at every step tau the gate turns the structural model AB on when its mean plan-score error over the windows
  completed in the last K = 50 steps is below BASE's. On-fraction in shifted episodes (rec_PRE) and in new nominal episodes
  (unadapted planner, env seed 7000, 10 episodes per task, generated once by `gen`).

Commands (gpu1: td.sh):  gen --task T   |   run --cell C --seed S   |   summarize
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import common.math as tdmath
from d01 import cell_parts, domain_of, dump
from d07 import fresh, interval
from d16 import make16
from d20 import run_set
from d21 import Adapter, CELLS, SHORT

OUT = '/mnt/newssd/cjkim/td/d24'
D21 = '/mnt/newssd/cjkim/td/d21'
H, K = 3, 50
CAND = ['BASE', 'A', 'AB']
NOM_EPS, NOM_SEED = 10, 7000


def cmd_gen(a):
	f = f'{a.out_root}/nominal_{a.task}.npz'
	if os.path.exists(f):
		print('exists', f)
		return
	os.makedirs(a.out_root, exist_ok=True)
	cfg, env, agent0, sh = make16(a.task)
	t0 = time.time()
	eps, d = run_set(agent0, env, sh, domain_of(a.task), 'nominal', NOM_EPS, True, NOM_SEED)
	np.savez_compressed(f, obs=d['obs'].astype(np.float32), act=d['act'].astype(np.float32), rew=d['rew'].astype(np.float32), fallen=d['fallen'])
	print(a.task, 'nominal', np.mean([e['ret'] for e in eps]), f'{time.time() - t0:.0f}s', flush=True)


@torch.no_grad()
def scores(agent, m, dyn, adp, obs, act, rew):
	"""Per-window plan-score error |S_c - S*| and latent consistency loss, episodes E x (T+1) x D. Returns E x n arrays."""
	cfg = agent.cfg
	g = agent.discount
	obs, act, rew = (torch.as_tensor(np.asarray(x, np.float32), device='cuda') for x in (obs, act, rew))
	E, T = act.shape[:2]
	n = T - H + 1
	zs = m.encode(obs.reshape(E * (T + 1), -1), None).reshape(E, T + 1, -1)
	z = zs[:, :n].reshape(E * n, -1)
	prev = torch.cat([torch.zeros_like(act[:, :1]), act[:, :n - 1]], 1).reshape(E * n, -1)
	S, disc, lat = torch.zeros(E * n, device='cuda'), 1.0, torch.zeros(E * n, device='cuda')
	for k in range(H):
		ak = act[:, k:k + n].reshape(E * n, -1)
		e = ak if adp is None else adp(ak, prev)
		S = S + disc * tdmath.two_hot_inv(m.reward(z, e, None), cfg).squeeze(-1)
		z = dyn(torch.cat([z, e], -1))
		lat = lat + cfg.rho ** k * F.mse_loss(z, zs[:, k + 1:k + 1 + n].reshape(E * n, -1), reduction='none').mean(-1)
		disc = disc * g
		prev = ak
	pa, _ = m.pi(z, None)
	S = S + disc * m.Q(z, pa if adp is None else adp(pa, prev), None, return_type='avg').squeeze(-1)
	# realized: true rewards and the frozen value at the true successor (identical for every candidate)
	r = sum(g ** k * rew[:, k:k + n] for k in range(H)).reshape(E * n)
	z3 = zs[:, H:H + n].reshape(E * n, -1)
	p3, _ = m.pi(z3, None)
	Sstar = r + g ** H * m.Q(z3, p3, None, return_type='avg').squeeze(-1)
	return (S - Sstar).abs().reshape(E, n).cpu().numpy(), (lat / H).reshape(E, n).cpu().numpy()


def gate_on(err_ab, err_base):
	"""On-fraction of the online gate: at step tau use windows starting in [tau - H - K + 1, tau - H]. E x n inputs."""
	E, n = err_ab.shape
	c_ab = np.concatenate([np.zeros((E, 1)), np.cumsum(err_ab, 1)], 1)
	c_b = np.concatenate([np.zeros((E, 1)), np.cumsum(err_base, 1)], 1)
	on = []
	for hi in range(K, n + 1):                                                # windows [hi - K, hi)
		on.append((c_ab[:, hi] - c_ab[:, hi - K]) < (c_b[:, hi] - c_b[:, hi - K]))
	return float(np.mean(on))


def load_models(cfg, agent0, folder):
	sd = torch.load(f'{folder}/models.pt', map_location='cuda')
	adp = Adapter(cfg.action_dim).cuda()
	adp.load_state_dict(sd['adapter'])
	out = {}
	for c in CAND:
		if c == 'A':
			out[c] = (agent0, agent0.model._dynamics, adp)
		else:
			ag = fresh(cfg)
			ag.model._dynamics.load_state_dict(sd[c])
			out[c] = (ag, ag.model._dynamics, adp if c == 'AB' else None)
	return out


def cmd_run(a):
	task, _ = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/{a.cell}/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	src = f'{a.d21_root}/{a.cell}/s{s:02d}'
	cfg, env, agent0, _ = make16(task)
	models = load_models(cfg, agent0, src)
	r21 = json.load(open(f'{src}/done.json'))
	rec = np.load(f'{src}/rec_PRE.npz')
	nom = np.load(f'{OUT}/nominal_{task}.npz')                            # generated once by gen (also for smoke tests)
	res = dict(cell=a.cell, seed=s, ret={c: float(np.mean([e['ret'] for e in r21[c]['shift']['episodes']])) for c in CAND},
			   selected_d21=r21['selected'], shift={}, nominal={})
	fl = rec['fallen']
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)[:, :rec['act'].shape[1] - H + 1].astype(bool)
	errs = {}
	for c, (ag, dyn, adp) in models.items():
		pe, le = scores(ag, ag.model, dyn, adp, rec['obs'], rec['act'], rec['rew'])
		pn, ln = scores(ag, ag.model, dyn, adp, nom['obs'], nom['act'], nom['rew'])
		errs[c] = (pe, pn)
		res['shift'][c] = dict(plan=float(pe.mean()), plan_fallen=float(pe[start].mean()) if start.any() else float('nan'),
							   plan_q90=float(np.quantile(pe, 0.9)), latent=float(le.mean()))
		res['nominal'][c] = dict(plan=float(pn.mean()), latent=float(ln.mean()))
	res['gate'] = {f'{x}_vs_BASE': dict(shift=gate_on(errs[x][0], errs['BASE'][0]), nominal=gate_on(errs[x][1], errs['BASE'][1])) for x in ('AB', 'A')}
	dump(f'{folder}/done.json', res)
	print(a.cell, s, {c: (round(v['plan'], 3), round(v['latent'], 6)) for c, v in res['shift'].items()}, 'gate', res['gate'], flush=True)


# ----------------------------------------------------------------------------- summary (registered analysis, design 24 §5)

def cmd_summarize(a):
	L, S = ['# 설계 24 결과 요약 (자동 생성, `d24.py summarize`)\n'], {}
	L.append('S: 기준 차이(후보 − 지금 방법)와 배치 return 차이의 seed 단위 상관. 양수가 맞는 방향(기준이 낮을수록 return이 높음). 후회 = 그 seed 최고 return − 고른 후보의 return.\n')
	win, motor_ok = 0, None
	for cell in CELLS:
		runs = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/{cell}/s*/done.json'))]
		if not runs:
			continue
		C = S[cell] = dict(n=len(runs))
		dret = np.array([r['ret'][c] - r['ret']['BASE'] for r in runs for c in ('A', 'AB')])
		out = {}
		for crit in ('plan', 'latent', 'plan_fallen', 'plan_q90'):
			d = np.array([r['shift'][c][crit] - r['shift']['BASE'][crit] for r in runs for c in ('A', 'AB')])
			ok = ~np.isnan(d)
			corr = float(np.corrcoef(-d[ok], dret[ok])[0, 1]) if ok.sum() > 2 and d[ok].std() > 0 else float('nan')
			sel = [min(CAND, key=lambda c: r['shift'][c][crit]) for r in runs]
			regret = float(np.mean([max(r['ret'].values()) - r['ret'][c] for r, c in zip(runs, sel)]))
			out[crit] = dict(corr=corr, regret=regret, picks={c: sel.count(c) for c in CAND})
		C['S'] = out
		C['regret_d21'] = float(np.mean([max(r['ret'].values()) - r['ret'][r['selected_d21']] for r in runs]))
		better = bool(out['plan']['corr'] > out['latent']['corr'])
		win += int(better)
		if cell == 'quadruped-run__motor_0.35':
			motor_ok = bool(out['plan']['regret'] <= 0.5 * out['latent']['regret'])
		g = {x: {k: interval(np.array([r['gate'][x][k] for r in runs])) for k in ('shift', 'nominal')} for x in ('AB_vs_BASE', 'A_vs_BASE')}
		C['G'] = g
		L.append(f'\n## {SHORT[cell]} (seed {len(runs)}개)\n')
		L.append('| 기준 | 상관 (−기준 차이, return 차이) | 그 기준으로 고를 때 후회 | 고른 횟수 (지금 방법 / A / AB) |')
		L.append('|---|---|---|---|')
		for crit, lab in (('plan', '계획 점수 오차 (주)'), ('latent', 'latent 예측 손실 (같은 창)'), ('plan_fallen', '계획 점수 오차, 넘어진 창'), ('plan_q90', '계획 점수 오차, 상위 10 %')):
			o = out[crit]
			L.append(f'| {lab} | {o["corr"]:+.2f} | {o["regret"]:.1f} | {o["picks"]["BASE"]} / {o["picks"]["A"]} / {o["picks"]["AB"]} |')
		L.append(f'\n참고: 설계 21의 실제 선택(떼어 둔 2 에피소드의 latent 손실)의 후회 {C["regret_d21"]:.1f}.')
		L.append('\n| 켜기 판단 (K = 50) | 바뀐 조건에서 켜진 비율 | 평소 조건에서 켜진 비율 |')
		L.append('|---|---|---|')
		for x, lab in (('AB_vs_BASE', '모듈 + 적응 대 지금 방법 (주)'), ('A_vs_BASE', '모듈만 대 지금 방법')):
			f = lambda iv: f'{iv["mean"]:.2f} [{iv["t"][0]:.2f}, {iv["t"][1]:.2f}]'
			L.append(f'| {lab} | {f(g[x]["shift"])} | {f(g[x]["nominal"])} |')
	S['S_wins'] = win
	S['S_motor_ok'] = motor_ok
	S['S_verdict'] = '신호 있음' if (win >= 3 and motor_ok) else '신호 없음'
	dg = S.get('walker-run__delay_1', {}).get('G', {}).get('AB_vs_BASE')
	S['G_verdict'] = ('켜기 판단 가능' if dg and dg['shift']['mean'] >= 0.9 and dg['nominal']['mean'] <= 0.1 else '켜기 판단 불가') if dg else None
	L.append('\n## 판정\n')
	L.append(f'- S: 계획 점수 오차의 상관이 latent 손실보다 큰 조건 {win} / 5, 모터 후회 절반 이하 {motor_ok} → **{S["S_verdict"]}** (기준: 셋 이상 + 모터)')
	if dg:
		L.append(f'- G (지연): 바뀐 조건 켜짐 {dg["shift"]["mean"]:.2f}, 평소 조건 켜짐 {dg["nominal"]["mean"]:.2f} → **{S["G_verdict"]}** (기준: 0.9 이상, 0.1 이하)')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['gen', 'run', 'summarize'])
	ap.add_argument('--task')
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d21_root', default=D21)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	{'gen': cmd_gen, 'run': cmd_run, 'summarize': cmd_summarize}[a.cmd](a)
