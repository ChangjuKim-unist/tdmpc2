"""Design 23 (research/docs/design23_latent_information_probe_ko.md): offline information probe, no rollouts.

Does the frozen TD-MPC2 latent z = enc(o) drop information that is needed to predict the SHIFTED dynamics? Two probes with the same
architecture, data, budget and selection rule predict the frozen-encoder targets z_{t+1}, z_{t+2}, z_{t+3} open-loop from
  Z  (z_t, a_t, a_{t+1}, a_{t+2})      z_t = enc(o_t), the frozen latent
  O  (o_t, a_t, a_{t+1}, a_{t+2})      the raw observation (standardised with training statistics)
Since z is a function of o, O can only gain if the latent drops usable information (given this amount of data).
Training data (per cell and seed, 50/50 sampling of the two halves as in the design 02 fine-tuning):
  AUG  design 21's 10 real episodes (d21/<cell>/sXX/data.npz) + design 22's 20 true-shift sim episodes with random bursts (aug.npz)
  NOM  the same 10 real episodes + the first 20 nominal sim episodes (the current method's data, d02 sim set)
Validation (checkpoint selection, same rule for both probes): real episode 10 and two episodes of the other half are held out of
training; the loss is evaluated every 500 updates and the best state is kept.
Evaluation: this seed's pooled design 21 evaluation episodes (rec_PRE, rec_BASE, rec_A, rec_AB: 4 x 20 shifted episodes, no probe or
model was trained on them). Error = rho-weighted mean over h = 1..3 of the per-dimension MSE (the consistency-loss form), all windows
and windows whose first state is fallen. Reference rows (recursive, not judged): pretrained dynamics, design 21 BASE, design 22 AUG2k.

Commands (gpu1: td.sh):  run --cell C --seed S   |   summarize
"""
import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from d01 import cell_parts, dump
from d02 import load_sim
from d07 import fresh, interval
from d16 import make16
from d21 import window_error

OUT = '/mnt/newssd/cjkim/td/d23'
D21 = '/mnt/newssd/cjkim/td/d21'
D22 = '/mnt/newssd/cjkim/td/d22'
CELLS = ['quadruped-run__leg_0', 'quadruped-run__motor_0.35', 'walker-run__friction_0.15']
SHORT = {'quadruped-run__leg_0': 'quadruped 다리 하나 끊김', 'quadruped-run__motor_0.35': 'quadruped 모터', 'walker-run__friction_0.15': 'walker 마찰'}
N_SIM = 20
H = 3
PROBES = ['Z', 'O']
DATA = ['AUG', 'NOM']
STEPS, BATCH, LR, WD, EVAL_EVERY, WIDTH = 20_000, 256, 1e-3, 1e-4, 500, 512
RATIO, MIN_CELLS = 0.8, 2


def simnorm(x, dim=8):
	s = x.shape
	return F.softmax(x.view(*s[:-1], -1, dim), dim=-1).view(*s)


class Probe(nn.Module):
	"""Two hidden layers (LayerNorm + Mish, as TD-MPC2's NormedLinear), output H latents, each SimNorm-ed like the targets."""

	def __init__(self, d_in, d_z):
		super().__init__()
		self.net = nn.Sequential(nn.Linear(d_in, WIDTH), nn.LayerNorm(WIDTH), nn.Mish(),
								 nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH), nn.Mish(), nn.Linear(WIDTH, H * d_z))
		self.d_z = d_z

	def forward(self, x):
		return simnorm(self.net(x).view(x.shape[0], H, self.d_z))


def windows(obs, act, z):
	"""Episodes -> per-window inputs: o_t, z_t, a_{t..t+H-1} flattened, targets z_{t+1..t+H}."""
	E, T = act.shape[:2]
	n = T - H + 1
	o0 = obs[:, :n].reshape(E * n, -1)
	z0 = z[:, :n].reshape(E * n, -1)
	a = torch.stack([act[:, h:h + n] for h in range(H)], 2).reshape(E * n, -1)
	tgt = torch.stack([z[:, h + 1:h + 1 + n] for h in range(H)], 2).reshape(E * n, H, -1)
	return o0, z0, a, tgt


def werr(pred, tgt, rho):
	w = torch.tensor([rho ** h for h in range(H)], device=pred.device)
	return ((pred - tgt) ** 2).mean(-1).mul(w).sum(-1) / H                  # per window, same form as the consistency loss


def to_t(x):
	return torch.as_tensor(np.asarray(x, np.float32), device='cuda')


@torch.no_grad()
def encode(m, obs):
	E, T1 = obs.shape[:2]
	return m.encode(obs.reshape(E * T1, -1), None).reshape(E, T1, -1)


def fit_probe(kind, halves, val, stats, d_z, rho, seed, steps):
	"""halves: two (o, z, a, tgt) training sets sampled 50/50; val: (o, z, a, tgt). Returns the best-validation probe."""
	mu, sd = stats[kind]
	inp = lambda o, z: (o if kind == 'O' else z)
	d_in = halves[0][0].shape[1] if kind == 'O' else d_z
	torch.manual_seed(seed)
	net = Probe(d_in + halves[0][2].shape[1], d_z).cuda()
	opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
	x_val = torch.cat([(inp(val[0], val[1]) - mu) / sd, val[2]], -1)
	best, best_state, log = float('inf'), None, []
	g = torch.Generator(device='cuda').manual_seed(seed)
	for step in range(1, steps + 1):
		loss = 0.0
		for o, z, a, tgt in halves:
			i = torch.randint(0, o.shape[0], (BATCH // 2,), device='cuda', generator=g)
			x = torch.cat([(inp(o[i], z[i]) - mu) / sd, a[i]], -1)
			loss = loss + 0.5 * werr(net(x), tgt[i], rho).mean()
		opt.zero_grad(set_to_none=True)
		loss.backward()
		torch.nn.utils.clip_grad_norm_(net.parameters(), 20.0)
		opt.step()
		if step % EVAL_EVERY == 0 or step == steps:
			net.eval()
			with torch.no_grad():
				v = float(werr(net(x_val), val[3], rho).mean())
			net.train()
			log.append(dict(step=step, train=float(loss), val=v))
			if v < best:
				best, best_state = v, copy.deepcopy(net.state_dict())
	net.load_state_dict(best_state)
	net.eval()
	return net, dict(best_val=best, best_step=min(log, key=lambda r: r['val'])['step'], log=log)


def cmd_run(a):
	task, _ = cell_parts(a.cell)
	s = a.seed
	folder = f'{a.out_root}/{a.cell}/s{s:02d}'
	if os.path.exists(f'{folder}/done.json'):
		print('exists, skip', folder, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	t_all = time.time()
	cfg, env, agent0, _ = make16(task)
	m = agent0.model
	rho = cfg.rho
	real = np.load(f'{a.d21_root}/{a.cell}/s{s:02d}/data.npz')
	aug = np.load(f'{a.d22_root}/{a.cell}/s{s:02d}/aug.npz')
	nom = load_sim(task)
	sets = {'real': (real['obs'], real['act']), 'aug': (aug['obs'], aug['act']),
			'nom': (nom['obs'][:N_SIM], nom['act'][:N_SIM])}
	W = {}
	for k, (o, ac) in sets.items():
		o, ac = to_t(o), to_t(ac)
		W[k] = windows(o, ac, encode(m, o))
	E_real = sets['real'][1].shape[0]
	n_real = (sets['real'][1].shape[1] - H + 1)
	cut = lambda w, lo, hi: tuple(x[lo:hi] for x in w)                       # windows are episode-major
	n_aug = sets['aug'][1].shape[1] - H + 1
	n_nom = sets['nom'][1].shape[1] - H + 1
	# held out for selection: the last real episode; for AUG one plain (index 9) and one burst (index 19) episode; for NOM the last two
	real_tr, real_va = cut(W['real'], 0, (E_real - 1) * n_real), cut(W['real'], (E_real - 1) * n_real, E_real * n_real)
	cat = lambda *ws: tuple(torch.cat(x, 0) for x in zip(*ws))
	aug_tr = cat(cut(W['aug'], 0, 9 * n_aug), cut(W['aug'], 10 * n_aug, 19 * n_aug))
	aug_va = cat(cut(W['aug'], 9 * n_aug, 10 * n_aug), cut(W['aug'], 19 * n_aug, 20 * n_aug))
	nom_tr, nom_va = cut(W['nom'], 0, (N_SIM - 2) * n_nom), cut(W['nom'], (N_SIM - 2) * n_nom, N_SIM * n_nom)
	data = {'AUG': ([real_tr, aug_tr], cat(real_va, aug_va)), 'NOM': ([real_tr, nom_tr], cat(real_va, nom_va))}

	# evaluation episodes: design 21 rec files of this seed (held out for every model and probe)
	recs = [np.load(f'{a.d21_root}/{a.cell}/s{s:02d}/rec_{k}.npz') for k in ('PRE', 'BASE', 'A', 'AB')]
	eo = np.concatenate([r['obs'] for r in recs], 0)
	ea = np.concatenate([r['act'] for r in recs], 0)
	fl = np.concatenate([r['fallen'] for r in recs], 0)
	start = np.concatenate([np.zeros_like(fl[:, :1]), fl[:, :-1]], 1)
	n_ev = ea.shape[1] - H + 1
	mask = torch.as_tensor(start[:, :n_ev].reshape(-1), device='cuda').bool()
	eo_t, ea_t = to_t(eo), to_t(ea)
	EV = windows(eo_t, ea_t, encode(m, eo_t))
	d_z = EV[1].shape[1]

	res = dict(cell=a.cell, seed=s, args=vars(a), n_eval_windows=int(EV[0].shape[0]), n_fallen=int(mask.sum()),
			   shapes=dict(obs=int(EV[0].shape[1]), z=d_z, act=int(ea.shape[2])))
	res['probe'], res['fit'] = {}, {}
	for dk, (halves, val) in data.items():
		tr_o = torch.cat([h[0] for h in halves], 0)
		tr_z = torch.cat([h[1] for h in halves], 0)
		stats = {'O': (tr_o.mean(0), tr_o.std(0) + 1e-3), 'Z': (tr_z.mean(0), tr_z.std(0) + 1e-3)}
		for kind in PROBES:
			t0 = time.time()
			net, info = fit_probe(kind, halves, val, stats, d_z, rho, 23_000 + s, a.steps)
			mu, sd = stats[kind]
			with torch.no_grad():
				x = torch.cat([((EV[0] if kind == 'O' else EV[1]) - mu) / sd, EV[2]], -1)
				e = torch.cat([werr(net(x[i:i + 8192]), EV[3][i:i + 8192], rho) for i in range(0, x.shape[0], 8192)])
				e1 = torch.cat([((net(x[i:i + 8192])[:, 0] - EV[3][i:i + 8192, 0]) ** 2).mean(-1) for i in range(0, x.shape[0], 8192)])
			res['probe'][f'{dk}_{kind}'] = dict(all=float(e.mean()), fallen=float(e[mask].mean()) if mask.any() else float('nan'),
												 h1=float(e1.mean()))
			res['fit'][f'{dk}_{kind}'] = dict(best_val=info['best_val'], best_step=info['best_step'], seconds=time.time() - t0,
											  log=info['log'])
			print(a.cell, s, dk, kind, {k: round(v, 6) for k, v in res['probe'][f'{dk}_{kind}'].items()},
				  'best step', info['best_step'], f'{time.time() - t0:.0f}s', flush=True)

	# reference: recursive latent models on the same evaluation episodes (not judged)
	res['ref'] = {'PRE': window_error(m, m._dynamics, None, cfg, eo, ea, start)}
	for name, path, key in (('BASE', f'{a.d21_root}/{a.cell}/s{s:02d}/models.pt', 'BASE'),
							('AUG2k', f'{a.d22_root}/{a.cell}/s{s:02d}/AUG2k_dyn.pt', None)):
		ag = fresh(cfg)
		sd_ = torch.load(path, map_location='cuda')
		ag.model._dynamics.load_state_dict(sd_[key] if key else sd_)
		res['ref'][name] = window_error(ag.model, ag.model._dynamics, None, cfg, eo, ea, start)
	print(a.cell, s, 'ref', {k: round(v['all'], 6) for k, v in res['ref'].items()}, flush=True)
	res['seconds'] = time.time() - t_all
	dump(f'{folder}/done.json', res)
	print(a.cell, s, 'done', f'{res["seconds"]:.0f}s', flush=True)


# ----------------------------------------------------------------------------- summary (registered analysis, design 23 §5)

def cmd_summarize(a):
	L, S = ['# 설계 23 결과 요약 (자동 생성, `d23.py summarize`)\n'], {}
	fmt = lambda iv: f'{iv["mean"]:.2f} [{iv["t"][0]:.2f}, {iv["t"][1]:.2f}]'
	L.append('값: 평가 에피소드(설계 21의 rec 파일)에서 3스텝 예측 오차의 비. 구간은 seed 단위 t 구간 97.5 %다.\n')
	support = 0
	for cell in CELLS:
		runs = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out_root}/{cell}/s*/done.json'))]
		if not runs:
			continue
		C = S[cell] = dict(n=len(runs))
		L.append(f'\n## {SHORT[cell]} (seed {len(runs)}개, 평가 구간 {runs[0]["n_eval_windows"]}개, 그중 넘어진 상태에서 시작 {np.mean([r["n_fallen"] for r in runs]):.0f}개)\n')
		L.append('| 데이터 | O / Z 모든 구간 | O / Z 넘어진 구간 | O / Z 1스텝만 | Z 오차 | O 오차 |')
		L.append('|---|---|---|---|---|---|')
		for dk in DATA:
			r_all = np.array([r['probe'][f'{dk}_O']['all'] / r['probe'][f'{dk}_Z']['all'] for r in runs])
			r_fl = np.array([r['probe'][f'{dk}_O']['fallen'] / r['probe'][f'{dk}_Z']['fallen'] for r in runs])
			r_h1 = np.array([r['probe'][f'{dk}_O']['h1'] / r['probe'][f'{dk}_Z']['h1'] for r in runs])
			za = np.mean([r['probe'][f'{dk}_Z']['all'] for r in runs])
			oa = np.mean([r['probe'][f'{dk}_O']['all'] for r in runs])
			C[dk] = dict(all=interval(r_all), fallen=interval(r_fl[~np.isnan(r_fl)]), h1=interval(r_h1), Z=float(za), O=float(oa))
			L.append(f'| {dk} | {fmt(C[dk]["all"])} | {fmt(C[dk]["fallen"])} | {fmt(C[dk]["h1"])} | {za:.5f} | {oa:.5f} |')
		ok = bool(C['AUG']['all']['mean'] <= RATIO and C['AUG']['all']['t'][1] < 1.0)
		C['support'] = ok
		support += int(ok)
		L.append(f'\n주 비교(AUG, 모든 구간): O / Z = {fmt(C["AUG"]["all"])} → **{"표현 병목 지지" if ok else "지지 안 함"}** (기준: 평균 {RATIO} 이하, 위 끝 < 1)')
		ref = {k: np.mean([r['ref'][k]['all'] for r in runs]) for k in ('PRE', 'BASE', 'AUG2k')}
		C['ref'] = {k: float(v) for k, v in ref.items()}
		C['ref_over_AUG_Z'] = {k: float(v / C['AUG']['Z']) for k, v in ref.items()}
		L.append('참고 (판정 없음, 재귀 3스텝 오차, 같은 평가 에피소드): ' + ', '.join(f'{k} {v:.5f}' for k, v in ref.items())
				 + f'. 탐침 Z(AUG) 대비: ' + ', '.join(f'{k} {v / C["AUG"]["Z"]:.2f}' for k, v in ref.items()))
		bs = [r['fit'][f'{dk}_{k}']['best_step'] for r in runs for dk in DATA for k in PROBES]
		L.append(f'고른 학습 단계(검증 최저): 중앙값 {int(np.median(bs))}, 최소 {min(bs)}, 최대 {max(bs)}.')
	S['verdict'] = '표현 병목 지지' if support >= MIN_CELLS else '지지 안 함'
	L.append(f'\n## 판정\n\n- 지지 조건 {support} / {len(CELLS)} → **{S["verdict"]}** (기준: 둘 이상)')
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['run', 'summarize'])
	ap.add_argument('--cell')
	ap.add_argument('--seed', type=int, default=1)
	ap.add_argument('--steps', type=int, default=STEPS, help='smoke tests only')
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--d21_root', default=D21)
	ap.add_argument('--d22_root', default=D22)
	ap.add_argument('--res_dir', default=OUT + '/res')
	a = ap.parse_args()
	{'run': cmd_run, 'summarize': cmd_summarize}[a.cmd](a)
