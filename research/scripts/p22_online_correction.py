"""Unregistered offline probe (no new rollouts): would an online per-step correction of the latent dynamics, estimated from the robot's
own most recent transitions, reduce the H-step prediction error on the states the deployed planner actually visits?

Data: design 20's evaluation episodes of the control arm (consensus planner with M2_CTRL; 20 shifted episodes per seed, rec_CTRL.npz).
Models: the pretrained dynamics d_s and the offline-adapted M2_CTRL. For every window start t the correction may use only transitions
that ended at or before t (causal). The correction is added to the dynamics output at every predicted step of the window.
  none        no correction
  last        latent offset = the last observed one-step residual  e_{t-1} = h(o_t) - d(h(o_{t-1}), a_{t-1})
  ema         exponential average of the residuals (weight 0.5 on the newest)
  rls_*       linear correction W phi(z, a) on the dynamics network's own last hidden features phi (plus a constant), W fitted online
              by recursive least squares within the episode (ridge delta, forgetting lambda); W starts at 0 at every episode
Error: the official consistency loss form (rho-weighted mean squared latent error over H = 3 steps), over all windows and over windows
whose first state is fallen. Reported as the ratio to 'none' of the same model, and M2 / d_s ratios.

Run (gpu1, from ~/tdmpc2):  GPU=3 research/scripts/td.sh research/scripts/p22_online_correction.py --seeds 8
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from d01 import cell_parts, dump
from d16 import make16

D20 = '/mnt/newssd/cjkim/td/d20'
CELLS = ['quadruped-run__leg_0', 'walker-run__delay_1', 'quadruped-run__motor_0.35', 'walker-run__friction_0.15']
RLS = {'rls_d1': (1.0, 1.0), 'rls_d10': (10.0, 1.0), 'rls_d100': (100.0, 1.0), 'rls_d10_f99': (10.0, 0.99)}
VARIANTS = ['none', 'last', 'ema'] + list(RLS)


@torch.no_grad()
def probe(dyn, enc, rho, obs, act, fallen, H=3):
	"""obs E x (T+1) x D, act E x T x A on cuda. Returns {variant: (all, fallen-start)} mean window errors."""
	E, T = act.shape[:2]
	Z = enc(obs.reshape(E * (T + 1), -1)).reshape(E, T + 1, -1)
	body, head = dyn[:-1], dyn[-1]

	def step(z, a):
		phi = body(torch.cat([z, a], -1))
		return head(phi), phi

	# one-step residuals along the episode (what an observer would see)
	pred1, phi1 = step(Z[:, :-1].reshape(E * T, -1), act.reshape(E * T, -1))
	res1 = (Z[:, 1:].reshape(E * T, -1) - pred1).reshape(E, T, -1)
	phi1 = torch.cat([phi1, torch.ones_like(phi1[:, :1])], -1).reshape(E, T, -1)
	L, Fd = res1.shape[-1], phi1.shape[-1]
	n = T - H + 1
	start_fallen = torch.cat([torch.zeros_like(fallen[:, :1]), fallen[:, :-1]], 1)[:, :n]
	out = {}
	for v in VARIANTS:
		errs = torch.zeros(E, n, device='cuda')
		off = torch.zeros(E, L, device='cuda')
		if v in RLS:
			delta, lam = RLS[v]
			W = torch.zeros(E, L, Fd, device='cuda')
			P = torch.eye(Fd, device='cuda').repeat(E, 1, 1) / delta
		for t in range(n):
			if t > 0:                                                       # transition (t-1 -> t) has just been observed
				e = res1[:, t - 1]
				if v == 'last':
					off = e
				elif v == 'ema':
					off = e if t == 1 else 0.5 * off + 0.5 * e
				elif v in RLS:
					f = phi1[:, t - 1]
					Pf = torch.bmm(P, f.unsqueeze(-1)).squeeze(-1)
					k = Pf / (lam + (f * Pf).sum(-1, keepdim=True))
					err = e - torch.bmm(W, f.unsqueeze(-1)).squeeze(-1)
					W = W + err.unsqueeze(-1) * k.unsqueeze(1)
					P = (P - k.unsqueeze(-1) * Pf.unsqueeze(1)) / lam
			z, tot = Z[:, t], torch.zeros(E, device='cuda')
			for h in range(H):
				zn, phi = step(z, act[:, t + h])
				if v in ('last', 'ema'):
					zn = zn + off
				elif v in RLS:
					fa = torch.cat([phi, torch.ones_like(phi[:, :1])], -1)
					zn = zn + torch.bmm(W, fa.unsqueeze(-1)).squeeze(-1)
				tot = tot + rho ** h * F.mse_loss(zn, Z[:, t + h + 1], reduction='none').mean(-1)
				z = zn
			errs[:, t] = tot / H
		m = start_fallen.bool()
		out[v] = (float(errs.mean()), float(errs[m].mean()) if m.any() else float('nan'), int(m.sum()))
	return out


def main(a):
	res = {}
	for cell in CELLS:
		task, _ = cell_parts(cell)
		cfg, env, agent, sh = make16(task)
		m = agent.model
		d_s = m._dynamics
		import copy
		d_s0 = copy.deepcopy(d_s).eval()
		res[cell] = {}
		for s in range(1, a.seeds + 1):
			folder = f'{D20}/{cell}/s{s:02d}'
			r = np.load(f'{folder}/rec_CTRL.npz')
			obs = torch.as_tensor(r['obs'], device='cuda')
			act = torch.as_tensor(r['act'], device='cuda')
			fl = torch.as_tensor(r['fallen'].astype(np.float32), device='cuda')
			m2 = copy.deepcopy(d_s0)
			m2.load_state_dict(torch.load(f'{folder}/M2_CTRL_dyn.pt', map_location='cuda'))
			m2.eval()
			enc = lambda x: m.encode(x, None)
			res[cell][s] = {'d_s': probe(d_s0, enc, cfg.rho, obs, act, fl), 'M2': probe(m2, enc, cfg.rho, obs, act, fl)}
			print(cell, s, {k: {v: round(x[0], 5) for v, x in d.items()} for k, d in res[cell][s].items()}, flush=True)
	dump(a.out, res)
	# table: ratio of seed means
	L = ['# p22 online correction probe (등록 안 함)\n', '값: 창 오차의 seed 평균 비. 분모는 같은 모델의 보정 없음. 괄호는 넘어진 상태에서 시작하는 창.\n']
	for cell in CELLS:
		L.append(f'\n## {cell}\n')
		L.append('| 보정 | d_s (모든 창 / 넘어진 창) | M2 (모든 창 / 넘어진 창) | d_s + 보정 / M2 보정 없음 (모든 창) |')
		L.append('|---|---|---|---|')
		R = res[cell]
		for v in VARIANTS:
			rat = lambda mdl, i: np.mean([R[s][mdl][v][i] for s in R]) / np.mean([R[s][mdl]['none'][i] for s in R])
			cross = np.mean([R[s]['d_s'][v][0] for s in R]) / np.mean([R[s]['M2']['none'][0] for s in R])
			L.append(f'| {v} | {rat("d_s", 0):.2f} / {rat("d_s", 1):.2f} | {rat("M2", 0):.2f} / {rat("M2", 1):.2f} | {cross:.2f} |')
	open(a.out.replace('.json', '.md'), 'w').write('\n'.join(L) + '\n')
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--seeds', type=int, default=8)
	ap.add_argument('--out', default='/mnt/newssd/cjkim/td/p22/probe.json')
	main(ap.parse_args())
