"""Design 28 §10: report-only additions registered on 2026-12-02 after an external review, before the summary of design 28 was
made. Nothing here enters the verdicts C1-C4. d28.py is not modified (its chains were running when this file was written).

  probe     admission ratio only (collect 10 episodes with the un-adapted planner, fit k on 8, score on 2): weak in-family
            shifts and mixed shifts. No retraining, no return comparison.
  simcheck  the retrained agent and the pretrained agent in the identified simulator (k-hat), 5 episodes each.
  gatefall  the gate once more in the shifted condition, recording gate state and fallen flags per step.
  report    tables for §10 (reads the JSON files of d28.py and of the three commands above).
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from d01 import cell_parts, domain_of, dump
from d06 import ConAgent
from d07 import fresh, interval
from d20 import run_set, summ
from d21 import window_error
from d26 import FIT_STEPS, Transform, fit_k, quad_layout, str_window_error
from d27 import PHYS, AgentGate, epm, fmt, kvec, make27
from d28 import NAME, OUT, R_EPS, SEEDS, SUB, TASK, THETA, cells, forced, kind_of, short

PROBE = {'motor_0.8': '모터 0.8배 (약한 계열 안)', 'motor_0.6': '모터 0.6배 (약한 계열 안)', 'leg_0.5': '다리 하나 0.5배 (약한 계열 안)',
		 'fit:0.15:0.35:1': '모터 0.35배 + 마찰 0.15배 (혼합)', 'fit:1:0.35:3': '모터 0.35배 + 몸통 질량 3배 (혼합)'}
P_SEEDS = [49, 50, 51, 52]
SIM_EPS, WIN = 5, 50
tag = lambda cond: cond.replace(':', '_')


def cmd_probe(a):
	s, folder = a.seed, f'{a.x_root}/probe/{tag(a.cond)}'
	out = f'{folder}/s{s:02d}.json'
	if os.path.exists(out):
		print('exists, skip', out, flush=True)
		return
	os.makedirs(folder, exist_ok=True)
	tau = json.load(open(PHYS))['tau']
	cfg, env, agent0, sh = make27(TASK)
	domain, lay = domain_of(TASK), quad_layout(env)
	for p in agent0.model.parameters():
		p.requires_grad_(False)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	keep, t0 = ('obs', 'act', 'rew'), time.time()
	eps1, d1 = run_set(agent0, env, sh, domain, a.cond, a.r_eps, False, 1000 + s)      # same collection as d28.py adapt
	eps2, d2 = run_set(agent0, env, sh, domain, a.cond, a.r_eps, False, 2000 + s)
	data = {k: np.concatenate([d1[k], d2[k]], 0) for k in keep}
	E = data['obs'].shape[0]
	held = [a.r_eps - 1, E - 1]
	train = [e for e in range(E) if e not in held]
	tf8, _ = fit_k(cfg, agent0.model, dyn0, lay, tau, {k: data[k][train] for k in keep}, s, a.fit_steps)
	es = str_window_error(agent0.model, dyn0, tf8, cfg, data['obs'][held], data['act'][held])['all']
	en = window_error(agent0.model, dyn0, None, cfg, data['obs'][held], data['act'][held])['all']
	tf, _ = fit_k(cfg, agent0.model, dyn0, lay, tau, data, s, a.fit_steps)
	res = dict(cond=a.cond, seed=s, collect=dict(round1=summ(eps1), round2=summ(eps2)), k8=[float(v) for v in tf8.kk()],
			   k=[float(v) for v in tf.kk()], held_str=es, held_nom=en, ratio=es / en, admitted=bool(es / en < THETA), seconds=time.time() - t0)
	dump(out, res)
	print('probe', a.cond, s, 'ratio', round(res['ratio'], 3), 'admitted', res['admitted'], 'k', [round(v, 2) for v in res['k']], flush=True)


def cmd_simcheck(a):
	s, root = a.seed, f'{a.out_root}/{a.cell}/s{a.seed:02d}'
	out = f'{a.x_root}/simcheck/{a.cell}/s{s:02d}.json'
	if os.path.exists(out) or not os.path.exists(f'{root}/RKF/final.pt'):
		print(a.cell, s, 'exists or no retrained agent, skip', flush=True)
		return
	os.makedirs(os.path.dirname(out), exist_ok=True)
	ad = json.load(open(f'{root}/done.json'))
	cfg, env, agent0, sh = make27(TASK)
	domain = domain_of(TASK)
	rk = fresh(cfg)
	rk.load(f'{root}/RKF/final.pt')
	res = dict(cell=a.cell, seed=s, k=ad['k'], admitted=ad['admitted'])
	for name, actor in (('PRE', agent0), ('RKF', rk)):
		eps, _ = run_set(actor, env, sh, domain, kvec(ad['k']), a.sim_eps, True, 6000 + s)
		res[name] = dict(summary=summ(eps), episodes=eps)
		print('simcheck', a.cell, s, name, {k_: round(v, 2) for k_, v in res[name]['summary'].items()}, flush=True)
	dump(out, res)


def cmd_gatefall(a):
	task, cond = cell_parts(a.cell)
	s, root = a.seed, f'{a.out_root}/{a.cell}/s{a.seed:02d}'
	out = f'{a.x_root}/gatefall/{a.cell}/s{s:02d}'
	if os.path.exists(out + '.json') or not os.path.exists(f'{root}/RKF/final.pt'):
		print(a.cell, s, 'exists or no retrained agent, skip', flush=True)
		return
	os.makedirs(os.path.dirname(out), exist_ok=True)
	ad = json.load(open(f'{root}/done.json'))
	cfg, env, agent0, sh = make27(task)
	domain, lay = domain_of(task), quad_layout(env)
	for p in agent0.model.parameters():
		p.requires_grad_(False)
	dyn0 = copy.deepcopy(agent0.model._dynamics).eval()
	base = fresh(cfg)
	base.model._dynamics.load_state_dict(torch.load(f'{root}/models.pt', map_location='cuda')['BASE'])
	rk = fresh(cfg)
	rk.load(f'{root}/RKF/final.pt')
	tf = Transform(lay, ad['tau'], np.asarray(ad['k'], np.float32))
	tf.k.requires_grad_(False)
	gate = AgentGate(agent0, dyn0, tf, ConAgent(base, dyn0), rk)
	eps, d = run_set(gate, env, sh, domain, cond, a.eval_eps, True, 7000 + s)
	on, fallen = np.array(gate.episodes, bool), np.asarray(d['fallen'], bool)
	np.savez_compressed(out + '.npz', on=on, fallen=fallen)
	res = dict(cell=a.cell, seed=s, admitted=ad['admitted'], summary=summ(eps), **fall_counts(on, fallen))
	dump(out + '.json', res)
	print('gatefall', a.cell, s, {k_: v for k_, v in res.items() if k_ not in ('summary',)}, flush=True)


def fall_counts(on, fallen):
	"""Fall onsets (not fallen -> fallen) in the WIN steps after a switch, and in all other steps; steps counted in each part."""
	n_sw = on_sw = off_sw = f_after = f_other = st_after = st_other = 0
	for o, f in zip(on, fallen):
		T = min(len(o), len(f))
		o, f = o[:T], f[:T]
		sw = np.nonzero(o[1:] != o[:-1])[0] + 1                               # step at which the other controller acts first
		after = np.zeros(T, bool)
		for t in sw:
			after[t:t + WIN] = True
		onset = np.zeros(T, bool)
		onset[1:] = f[1:] & ~f[:-1]
		n_sw += len(sw)
		on_sw += int(o[sw].sum())
		off_sw += int((~o[sw]).sum())
		f_after += int(onset[after].sum())
		f_other += int(onset[~after].sum())
		st_after += int(after.sum())
		st_other += int((~after).sum())
	return dict(episodes=len(on), switches=n_sw, to_on=on_sw, to_off=off_sw, falls_after=f_after, falls_other=f_other,
				steps_after=st_after, steps_other=st_other)


def cmd_report(a):
	ld = lambda f: json.load(open(f)) if os.path.exists(f) else None
	L = ['# 설계 28 §10 추가 보고 (자동 생성, `d28x.py report`). 판정 C1–C4에 쓰지 않는다.\n']
	R = {}

	L.append('## 10.1 입장 시험 없음 대조 − 지금 방법 (seed 49–56, t 구간 97.5 %)\n')
	L.append('| 조건 | seed 수 | 바뀐 조건 return 차이 | 등록한 해석 |')
	L.append('|---|---|---|---|')
	for cell in cells():
		if kind_of(cell) not in ('friction', 'mass'):
			continue
		ss = [s for s in SUB if ld(f'{a.out_root}/{cell}/s{s:02d}/G/done.json') and ld(f'{a.out_root}/{cell}/s{s:02d}/done.json')]
		if len(ss) < 2:
			continue
		g = np.array([epm(ld(f'{a.out_root}/{cell}/s{s:02d}/G/done.json')['shift']['episodes']) for s in ss])
		b = np.array([epm(ld(f'{a.out_root}/{cell}/s{s:02d}/done.json')['BASE']['shift']['episodes']) for s in ss])
		iv = interval(g - b)
		lo, hi = iv['t']
		read = '입장 시험이 손해를 막았다' if hi < 0 else ('입장 시험이 이득을 버렸다' if lo > 0 else '필요성은 보이지 않았다')
		R.setdefault('noadm', {})[cell] = dict(seeds=ss, iv=iv, reading=read)
		L.append(f'| {short(cell)} | {len(ss)} | {fmt(iv)} | {read} |')

	L.append('\n## 10.2 재학습 agent의 식별 시뮬레이터 안 return (5 에피소드, 환경 seed 6000 + s)\n')
	L.append('| 조건 | seed 수 | 사전학습 agent | 재학습 agent | 재학습 − 사전학습 [t 구간 97.5 %] | 재학습 ≤ 사전학습인 seed |')
	L.append('|---|---|---|---|---|---|')
	for cell in cells():
		rows = {s: ld(f'{a.x_root}/simcheck/{cell}/s{s:02d}.json') for s in SEEDS}
		rows = {s: v for s, v in rows.items() if v}
		if len(rows) < 2:
			continue
		p = np.array([epm(v['PRE']['episodes']) for v in rows.values()])
		r = np.array([epm(v['RKF']['episodes']) for v in rows.values()])
		bad = [s for s, x, y in zip(rows, p, r) if y <= x]
		R.setdefault('simcheck', {})[cell] = dict(seeds=sorted(rows), pre=float(p.mean()), rkf=float(r.mean()), iv=interval(r - p), not_better=bad)
		L.append(f'| {short(cell)} | {len(rows)} | {p.mean():.0f} | {r.mean():.0f} | {fmt(interval(r - p))} | {bad if bad else "없음"} |')

	L.append('\n## 10.3 입장 비만 잰 조건 (재학습 없음, seed 49–52)\n')
	L.append(f'| 조건 | seed 수 | 비 (최소–최대) | 입장한 seed (비 < {THETA}) | 맞춘 k (최소–최대) | 수집 return |')
	L.append('|---|---|---|---|---|---|')
	for cond, nm in PROBE.items():
		rows = [v for v in (ld(f'{a.x_root}/probe/{tag(cond)}/s{s:02d}.json') for s in P_SEEDS) if v]
		if not rows:
			continue
		r, k = np.array([v['ratio'] for v in rows]), np.array([v['k'] for v in rows])
		c = np.mean([(v['collect']['round1']['ret'] + v['collect']['round2']['ret']) / 2 for v in rows])
		R.setdefault('probe', {})[cond] = dict(n=len(rows), ratio=[float(x) for x in r], admitted=int(sum(v['admitted'] for v in rows)),
											  k_min=float(k.min()), k_max=float(k.max()), collect_ret=float(c))
		L.append(f'| {nm} | {len(rows)} | {r.min():.2f}–{r.max():.2f} | {sum(v["admitted"] for v in rows)} / {len(rows)} | {k.min():.2f}–{k.max():.2f} | {c:.0f} |')

	L.append('\n## 10.4 입장한 seed와 입장하지 않은 seed (바뀐 조건 return, seed 평균)\n')
	L.append('| 조건 | 묶음 | seed 수 | 비 (최소–최대) | 적응 없음 | 지금 방법 | 방법 |')
	L.append('|---|---|---|---|---|---|---|')
	for cell in cells():
		AD = {s: ld(f'{a.out_root}/{cell}/s{s:02d}/done.json') for s in SEEDS}
		AD = {s: v for s, v in AD.items() if v}
		for nm, ss in (('입장', [s for s in AD if AD[s]['admitted']]), ('입장 안 함', [s for s in AD if not AD[s]['admitted']])):
			if not ss:
				continue
			pre = np.mean([epm(AD[s]['PRE']['shift']['episodes']) for s in ss])
			bas = np.mean([epm(AD[s]['BASE']['shift']['episodes']) for s in ss])
			G = [ld(f'{a.out_root}/{cell}/s{s:02d}/G/done.json') for s in ss] if nm == '입장' else None
			m = (np.mean([epm(g['shift']['episodes']) for g in G]) if all(G) else float('nan')) if G else bas
			r = [AD[s]['ratio'] for s in ss]
			R.setdefault('split', {}).setdefault(cell, {})[nm] = dict(seeds=ss, pre=float(pre), base=float(bas), M=float(m))
			L.append(f'| {short(cell)} | {nm} | {len(ss)} | {min(r):.2f}–{max(r):.2f} | {pre:.0f} | {bas:.0f} | {m:.0f} |')

	L.append(f'\n## 10.5 전환 직후의 넘어짐 (게이트를 한 번 더 굴림, 바뀐 조건 20 에피소드, 환경 seed 7000 + s, seed 49–56)\n')
	L.append(f'| 조건 | seed 수 | 에피소드당 전환 (켜짐 / 꺼짐) | 전환 뒤 {WIN}스텝 안: 넘어짐 / 1000스텝 | 그 밖: 넘어짐 / 1000스텝 | 넘어짐 수 (전환 뒤 / 그 밖) |')
	L.append('|---|---|---|---|---|---|')
	for cell in cells():
		rows = [v for v in (ld(f'{a.x_root}/gatefall/{cell}/s{s:02d}.json') for s in SUB) if v]
		if not rows:
			continue
		t = {k_: sum(v[k_] for v in rows) for k_ in ('episodes', 'to_on', 'to_off', 'falls_after', 'falls_other', 'steps_after', 'steps_other')}
		R.setdefault('gatefall', {})[cell] = dict(n=len(rows), **t)
		ra = 1000 * t['falls_after'] / max(t['steps_after'], 1)
		ro = 1000 * t['falls_other'] / max(t['steps_other'], 1)
		L.append(f'| {short(cell)} | {len(rows)} | {t["to_on"] / t["episodes"]:.2f} / {t["to_off"] / t["episodes"]:.2f} | {ra:.2f} | {ro:.2f} | {t["falls_after"]} / {t["falls_other"]} |')

	L.append('\n## 10.6 적응에 든 시간과 마지막 체크포인트\n')
	L.append('| 조건 | 팔 | seed 수 | 재학습 시간 (시간, 평균, 공유 GPU) | 마지막 시점 return < 곡선 최고 − 100인 seed | 바뀐 조건 return < 적응 없음인 seed |')
	L.append('|---|---|---|---|---|---|')
	for cell in cells():
		for arm in ('RKF', 'F'):
			rows = {s: ld(f'{a.out_root}/{cell}/s{s:02d}/{arm}/done.json') for s in SEEDS}
			rows = {s: v for s, v in rows.items() if v}
			if not rows:
				continue
			hrs = np.mean([v['train_seconds'] for v in rows.values()]) / 3600
			drop = [s for s, v in rows.items() if v['curve'][-1]['ret'] < max(e['ret'] for e in v['curve']) - 100]
			below = [s for s, v in rows.items() if epm(v['shift']['episodes']) < epm(ld(f'{a.out_root}/{cell}/s{s:02d}/done.json')['PRE']['shift']['episodes'])]
			R.setdefault('time', {}).setdefault(cell, {})[arm] = dict(n=len(rows), hours=float(hrs), last_below_best=drop, below_pre=below)
			L.append(f'| {short(cell)} | {NAME[arm]} | {len(rows)} | {hrs:.1f} | {drop if drop else "없음"} | {below if below else "없음"} |')

	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/addendum.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/addendum.json', R)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('cmd', choices=['probe', 'simcheck', 'gatefall', 'report'])
	ap.add_argument('--cell')
	ap.add_argument('--cond')
	ap.add_argument('--seed', type=int, default=49)
	ap.add_argument('--r_eps', type=int, default=R_EPS)
	ap.add_argument('--fit_steps', type=int, default=FIT_STEPS)
	ap.add_argument('--sim_eps', type=int, default=SIM_EPS)
	ap.add_argument('--eval_eps', type=int, default=20)
	ap.add_argument('--out_root', default=OUT)
	ap.add_argument('--x_root', default=OUT + '_x')
	ap.add_argument('--res_dir', default=OUT + '_x/res')
	a = ap.parse_args()
	globals()['cmd_' + a.cmd](a)
