"""Design 19 (research/docs/design19_getup_handover_ko.md): the learner always acts; when it has lain fallen for k consecutive steps the
frozen pretrained agent takes over inside the episode, and hands back after m consecutive upright steps.

Online fine-tuning of every component as design 13 / 18's RAW (one update per environment step after a 5,000-step seed phase run by the
pretrained agent). Arms:
  GETUP  takeover as above; the transition on which the takeover fires is stored with terminated = 1, so the learner's TD target does not
         bootstrap through the frozen agent's get-up (the official TD target already uses the buffer's terminated flag; the planner and the
         termination head are untouched because episodic stays false)
  FREE   the same takeover, every transition stored with terminated = 0
  RAW    no takeover (design 18's d18.py RAW is the code of record; seeds 4, 5 run there with --out_root of this design)
Every executed transition, whoever acted, goes into the learner's buffer.

Commands (from ~/tdmpc2 on gpu1, or with td4.sh on gpu4):
  falls     --cell C        fall-length measurement for choosing k (frozen agent and design 13 RAW checkpoints; no design-19 run is used)
  select_k                  the registered k rule (§3) on the two measurement files -> {out}/k.json
  run       --cell C --arm GETUP|FREE --seed S [--k K --m M]   (k, m default to {out}/k.json)
  summarize
Smoke tests must pass --out_root (another folder) and may shorten with --steps / --seed_steps / --eval_freq / --eval_eps.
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

from common.buffer import Buffer

from d01 import Shifter, angvel, cell_parts, domain_of, dump, fallen, make, phys_of, reseed_env, run_episode, summary
from d07 import fresh
from d13 import to_td
from d17 import labels, ckpt, SEEDS as D13_SEEDS, STEPS as D13_STEPS

OUT = '/mnt/newssd/cjkim/td/d19'
D18 = '/mnt/newssd/cjkim/td/d18'
CELLS = ['quadruped-run__motor_0.35', 'walker-run__friction_0.15']
SHORT = {'quadruped-run__motor_0.35': 'quadruped 모터', 'walker-run__friction_0.15': 'walker 마찰'}
ARMS = ['RAW', 'GETUP', 'FREE']
ANAME = {'RAW': 'RAW (늘 학습자)', 'GETUP': '일으켜 세우기 + 끝 처리', 'FREE': '일으켜 세우기만'}
SEEDS = (1, 2, 3, 4, 5)
K_GRID = (3, 5, 10, 15, 20, 30)
C1_MAX, C2_MIN = 0.2, 0.5                                                   # §3 rule
WIN = 10                                                                    # steps on each side of a switch for the switch smoothness


def fall_runs(flags):
	"""Lengths of maximal runs of consecutive fallen steps (a run still open at the episode end is counted as observed)."""
	out, n = [], 0
	for f in flags:
		if f:
			n += 1
		elif n:
			out.append(n)
			n = 0
	if n:
		out.append(n)
	return out


def flags_episode(agent, env, domain, eval_mode):
	p = phys_of(env)
	obs, done, t, fl = env.reset(), False, 0, []
	while not done:
		obs, r, done, _ = env.step(agent.act(obs, t0=t == 0, eval_mode=eval_mode))
		fl.append(bool(fallen(domain, p)))
		t += 1
	return fl


# ----------------------------------------------------------------------------- §3 measurement for k (before any design-19 run)

def cmd_falls(a):
	task, cond = cell_parts(a.cell)
	cfg, env, agent = make(task, compile_=False, seed=1)
	domain = domain_of(task)
	Shifter(phys_of(env)).set(cond)
	out = dict(cell=a.cell, frozen=[], ckpts={})
	reseed_env(env, 6000)
	for _ in range(a.frozen_eps):                                           # the pretrained agent, training collection (noise on), as in design 18
		out['frozen'].append(fall_runs(flags_episode(agent, env, domain, False)))
	lab = labels(a.cell)
	for s in D13_SEEDS:
		for k in D13_STEPS:
			agent.load(ckpt(s, k, a.cell))
			reseed_env(env, 6100 + 10 * s + k // 10000)
			runs = [fall_runs(flags_episode(agent, env, domain, False)) for _ in range(a.ckpt_eps)]
			out['ckpts'][f'{s}_{k}'] = dict(label=lab[s, k]['label'], runs=runs)
			print(a.cell, s, k, lab[s, k]['label'], [sum(r) for r in runs], flush=True)
	os.makedirs(a.out_root, exist_ok=True)
	dump(f'{a.out_root}/falls_{a.cell}.json', out)


def k_stats(d, k):
	normal = [x for ep in d['frozen'] for x in ep] + [x for c in d['ckpts'].values() if c['label'] == 'recovered' for ep in c['runs'] for x in ep]
	coll = [x for c in d['ckpts'].values() if c['label'] == 'collapsed' for ep in c['runs'] for x in ep]
	c1 = float(np.mean([x > k for x in normal])) if normal else float('nan')
	c2 = float(sum(max(0, x - k) for x in coll) / max(sum(coll), 1))
	return dict(c1=c1, c2=c2, n_normal=len(normal), n_coll=len(coll))


def cmd_select_k(a):
	D = {c: json.load(open(f'{a.out_root}/falls_{c}.json')) for c in CELLS}
	table = {c: {k: k_stats(D[c], k) for k in K_GRID} for c in CELLS}
	ok = [k for k in K_GRID if all(table[c][k]['c1'] <= C1_MAX and table[c][k]['c2'] >= C2_MIN for c in CELLS)]
	if ok:
		k, how = ok[0], 'both criteria in both conditions'
	else:
		c1ok = [k for k in K_GRID if all(table[c][k]['c1'] <= C1_MAX for c in CELLS)]
		k, how = (c1ok[0], 'C1 only (no k met C2)') if c1ok else (K_GRID[-1], 'no k met C1; largest k')
	res = dict(k=k, m=2 * k, how=how, table={c: {str(kk): v for kk, v in t.items()} for c, t in table.items()})
	for c in CELLS:
		print(c, ' '.join(f'k{kk}: C1 {v["c1"]:.2f} C2 {v["c2"]:.2f}' for kk, v in table[c].items()), f'(normal falls {table[c][K_GRID[0]]["n_normal"]}, collapsed falls {table[c][K_GRID[0]]["n_coll"]})')
	print('chosen', res['k'], res['m'], how)
	dump(f'{a.out_root}/k.json', res)


# ----------------------------------------------------------------------------- training run

def episode(learner, frozen, buffer, env, domain, step, seed_steps, k, m, terminal, seed_phase):
	"""One training episode. Seed phase: the frozen (= pretrained) agent acts throughout. Otherwise the learner acts, the frozen agent takes
	over after k consecutive fallen steps and hands back after m consecutive upright steps. The learner updates once per step after the
	seed phase."""
	p = phys_of(env)
	obs, done, t = env.reset(), False, 0
	tds, acts, av, ctrl_log, sw_idx = [to_td(env, obs)], [], [], [], []
	R_, falls, fsteps, prev, last = 0.0, 0, 0, False, {}
	ctrl, new_seg, run_f, run_u, takeovers, handbacks = ('F' if seed_phase else 'L'), True, 0, 0, 0, 0
	while not done:
		actor = learner if ctrl == 'L' else frozen
		a = actor.act(obs, t0=new_seg, eval_mode=False)
		new_seg = False
		ctrl_log.append(ctrl)
		obs, r, done, _ = env.step(a)
		R_ += float(r)
		t += 1
		f = bool(fallen(domain, p))
		falls += int(f and not prev)
		fsteps += int(f)
		prev = f
		td = to_td(env, obs, a, r)
		if not seed_phase:
			if ctrl == 'L':
				run_f = run_f + 1 if f else 0
				if run_f >= k:
					ctrl, new_seg, run_u = 'F', True, 0
					takeovers += 1
					sw_idx.append(t - 1)
					if terminal:
						td['terminated'][0] = 1.0
			else:
				run_u = run_u + 1 if not f else 0
				if run_u >= m:
					ctrl, new_seg, run_f = 'L', True, 0
					handbacks += 1
					sw_idx.append(t - 1)
		tds.append(td)
		av.append(angvel(domain, p))
		acts.append(a.numpy())
		if step >= seed_steps and buffer.num_eps > 0:
			last = learner.update(buffer)
		step += 1
	A = np.asarray(acts)
	d2 = ((A[2:] - 2 * A[1:-1] + A[:-2]) ** 2).sum(1)
	near = sorted({j for i in sw_idx for j in range(max(0, i - WIN - 1), min(len(d2), i + WIN))})
	m_ = dict(ret=R_, falls=falls, fallen_frac=fsteps / t, fallen_steps=fsteps, smooth=float(d2.mean()),
			  effort=float((A ** 2).sum(1).mean()), angvel_rms=float(np.sqrt(np.mean(np.square(av)))),
			  takeovers=takeovers, handbacks=handbacks, frozen_steps=int(sum(c == 'F' for c in ctrl_log)),
			  smooth_switch=(float(d2[near].mean()) if near else None))
	return m_, torch.cat(tds), step, last


def cmd_run(a):
	task, cond = cell_parts(a.cell)
	folder = f'{a.out_root}/{a.cell}/{a.arm}_s{a.seed}'
	if os.path.exists(f'{folder}/final.pt'):
		return
	if a.k is None:
		kj = json.load(open(f'{a.out_root}/k.json'))
		a.k, a.m = kj['k'], kj['m']
	os.makedirs(folder, exist_ok=True)
	cfg, env, learner = make(task, compile_=True, seed=a.seed)
	fcfg = copy.copy(cfg)
	fcfg.compile = False
	frozen = fresh(fcfg)                                                    # the pretrained agent, never updated
	cfg.steps = a.steps + a.seed_steps
	cfg.buffer_size = cfg.steps + 1000
	buffer = Buffer(cfg)
	domain = domain_of(task)
	Shifter(phys_of(env)).set(cond)
	log = dict(cell=a.cell, arm=a.arm, args=vars(a), evals=[], train=[])
	step, t0 = 0, time.time()

	def evaluate():
		reseed_env(env, 4000 + len(log['evals']))                         # same evaluation seeds as design 18
		eps = [run_episode(learner, env, domain, True)[0] for _ in range(a.eval_eps)]
		e = dict(step=step, seconds=time.time() - t0, **summary(eps))
		log['evals'].append(e)
		dump(f'{folder}/log.json', log)
		print(a.cell, a.arm, a.seed, 'eval', {k: round(v, 2) for k, v in e.items()}, flush=True)

	next_eval = 0
	while step < cfg.steps:
		if step >= next_eval:
			evaluate()
			next_eval += a.eval_freq
		seed_phase = step < a.seed_steps
		start = step
		m_, td, step, last = episode(learner, frozen, buffer, env, domain, step, a.seed_steps, a.k, a.m, a.arm == 'GETUP', seed_phase)
		buffer.add(td)
		log['train'].append(dict(start=start, step=step, role='seed' if seed_phase else 'learner', **m_, **{k: float(v) for k, v in last.items()}))
		if len(log['train']) % 20 == 0:
			tr = log['train'][-20:]
			print(a.cell, a.arm, a.seed, 'train', step, round(float(np.mean([x['ret'] for x in tr])), 1), 'takeovers', sum(x['takeovers'] for x in tr),
				  'frozen steps', sum(x['frozen_steps'] for x in tr), f'{step / (time.time() - t0):.1f} steps/s', flush=True)
	evaluate()
	learner.save(f'{folder}/final.pt')
	log['seconds'] = time.time() - t0
	dump(f'{folder}/log.json', log)
	print(a.cell, a.arm, a.seed, 'done', flush=True)


# ----------------------------------------------------------------------------- summary (registered analysis, design 19 §5)

def log_path(root, cell, arm, s):
	if arm == 'RAW':
		return f'{D18 if s <= 3 else root}/{cell}/RAW_s{s}/log.json'
	return f'{root}/{cell}/{arm}_s{s}/log.json'


def run_stats(g):
	tr = g['train']
	ev = g['evals']
	upd = [t for t in tr if t['role'] != 'seed']
	first = [t for t in upd if t['start'] < 25_000]
	lastw = [t for t in upd if t['start'] >= 85_000]
	sw = [t['smooth_switch'] for t in upd if t.get('smooth_switch') is not None]
	return dict(cum_fallen=int(sum(t['fallen_steps'] for t in tr)), end=float(np.mean([e['ret'] for e in ev[-3:]])),
				end_fallen=float(np.mean([e['fallen_frac'] for e in ev[-3:]])), min_eval=float(min(e['ret'] for e in ev)),
				takeovers=int(sum(t.get('takeovers', 0) for t in upd)), takeovers_first=int(sum(t.get('takeovers', 0) for t in first)),
				takeovers_last=int(sum(t.get('takeovers', 0) for t in lastw)),
				frozen_share=float(sum(t.get('frozen_steps', 0) for t in upd) / max(1, sum(t['step'] - t['start'] for t in upd))),
				learner_falls_last=float(np.mean([t['falls'] for t in lastw])) if lastw else float('nan'),
				train_ret=float(np.mean([t['ret'] for t in upd])), smooth=float(np.mean([t['smooth'] for t in upd])),
				smooth_switch=float(np.mean(sw)) if sw else float('nan'), effort=float(np.mean([t['effort'] for t in upd])),
				angvel=float(np.mean([t['angvel_rms'] for t in upd])))


def cmd_summarize(a):
	L, S, R_ = ['# 설계 19 결과 요약 (자동 생성, `d19.py summarize`)\n'], {}, {}
	L.append('넘어진 시간 누적 = 학습 에피소드 전체(처음 5,000 스텝 포함, 누가 움직였든)에서 넘어져 있던 스텝 수의 합. 끝점 = 학습자 단독 평가(10 에피소드)의 마지막 세 번 평균. '
			 'RAW seed 1–3은 설계 18의 RAW 실행이다.\n')
	for cell in CELLS:
		for arm in ARMS:
			for s in SEEDS:
				f = log_path(a.out_root, cell, arm, s)
				if os.path.exists(os.path.dirname(f) + '/final.pt'):
					R_[cell, arm, s] = run_stats(json.load(open(f)))
	for cell in CELLS:
		L.append(f'\n## {SHORT[cell]}\n')
		L.append('| 팔 | seed | 넘어진 시간 누적 | 끝점 | 끝점 넘어져 있는 시간 | 평가 최저 | 넘겨받기 (전체 / 처음 2만 / 마지막 2만) | 얼린 agent가 움직인 스텝 비율 | 학습 에피소드 평균 return |')
		L.append('|---|---|---|---|---|---|---|---|---|')
		for arm in ARMS:
			for s in SEEDS:
				r = R_.get((cell, arm, s))
				if r is None:
					continue
				L.append(f'| {ANAME[arm]} | {s} | {r["cum_fallen"]:,} | {r["end"]:.0f} | {r["end_fallen"]:.3f} | {r["min_eval"]:.0f} | '
						 f'{r["takeovers"]} / {r["takeovers_first"]} / {r["takeovers_last"]} | {r["frozen_share"]:.3f} | {r["train_ret"]:.0f} |')
	pairs = [(c, s) for c in CELLS for s in SEEDS if (c, 'GETUP', s) in R_ and (c, 'RAW', s) in R_]
	lower = [R_[c, 'GETUP', s]['cum_fallen'] < R_[c, 'RAW', s]['cum_fallen'] for c, s in pairs]
	if len(pairs) < 10:
		verdict = f'미완 (짝 {len(pairs)} / 10)'
	else:
		verdict = '통과' if sum(lower) >= 9 else '아님'
	S['primary'] = dict(pairs=len(pairs), lower=int(sum(lower)), verdict=verdict)
	L.append('\n## 주 판정: 일으켜 세우기 + 끝 처리의 넘어진 시간 누적이 RAW보다 낮은가 (같은 조건·seed 짝 10개, 9개 이상이면 통과)\n')
	L.append(f'- 낮은 짝 {sum(lower)} / {len(pairs)} → **{verdict}**')
	L.append('\n## 보조 비교 (보고만, 같은 조건·seed 짝의 차이)\n')
	L.append('| 비교 | 답하는 질문 | 넘어진 시간 누적 차이 (짝별) | 끝점 차이 (짝별) | 마지막 2만 스텝 학습 에피소드당 넘어짐 사건 차이 (짝별) |')
	L.append('|---|---|---|---|---|')
	for x, y, q in (('GETUP', 'RAW', '방법 전체의 효과'), ('GETUP', 'FREE', '끝 처리가 무엇을 더하는가 (넘겨받기에 기대는가)'), ('FREE', 'RAW', '넘겨받기만의 효과')):
		ps = [(c, s) for c in CELLS for s in SEEDS if (c, x, s) in R_ and (c, y, s) in R_]
		S[f'{x}-{y}'] = {k: [R_[c, x, s][k] - R_[c, y, s][k] for c, s in ps] for k in ('cum_fallen', 'end', 'learner_falls_last')}
		L.append(f'| {ANAME[x]} − {ANAME[y]} | {q} | ' + ' | '.join(', '.join(f'{v:+,.0f}' if k != 'learner_falls_last' else f'{v:+.2f}' for v in S[f'{x}-{y}'][k]) or '–'
																	 for k in ('cum_fallen', 'end', 'learner_falls_last')) + ' |')
	L.append('\n## 동작 품질 (조건별 seed 평균, 학습 에피소드)\n')
	L.append('| 조건 | 팔 | 부드러움 | 전환 둘레 부드러움 | 노력 | 흔들림 |')
	L.append('|---|---|---|---|---|---|')
	for cell in CELLS:
		for arm in ARMS:
			rs = [R_[cell, arm, s] for s in SEEDS if (cell, arm, s) in R_]
			if rs:
				L.append(f'| {SHORT[cell]} | {ANAME[arm]} | {np.mean([r["smooth"] for r in rs]):.2f} | {np.nanmean([r["smooth_switch"] for r in rs]) if arm != "RAW" else float("nan"):.2f} | '
						 f'{np.mean([r["effort"] for r in rs]):.2f} | {np.mean([r["angvel"] for r in rs]):.2f} |')
	S['runs'] = {f'{c}|{arm}|{s}': v for (c, arm, s), v in R_.items()}
	os.makedirs(a.res_dir, exist_ok=True)
	open(f'{a.res_dir}/summary.md', 'w').write('\n'.join(L) + '\n')
	dump(f'{a.res_dir}/summary.json', S)
	print('\n'.join(L))


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	sub = ap.add_subparsers(dest='cmd', required=True)
	p = sub.add_parser('falls')
	p.add_argument('--cell', choices=CELLS, required=True)
	p.add_argument('--frozen_eps', type=int, default=20)
	p.add_argument('--ckpt_eps', type=int, default=2)
	p.add_argument('--out_root', default=OUT)
	p = sub.add_parser('select_k')
	p.add_argument('--out_root', default=OUT)
	p = sub.add_parser('run')
	p.add_argument('--cell', choices=CELLS, required=True)
	p.add_argument('--arm', choices=['GETUP', 'FREE'], required=True)
	p.add_argument('--seed', type=int, default=1)
	p.add_argument('--k', type=int, default=None)                           # default: the registered value in {out_root}/k.json
	p.add_argument('--m', type=int, default=None)
	p.add_argument('--steps', type=int, default=100_000)
	p.add_argument('--seed_steps', type=int, default=5_000)
	p.add_argument('--eval_freq', type=int, default=10_000)
	p.add_argument('--eval_eps', type=int, default=10)
	p.add_argument('--out_root', default=OUT)
	p = sub.add_parser('summarize')
	p.add_argument('--out_root', default=OUT)
	p.add_argument('--res_dir', default=f'{OUT}/res')
	a = ap.parse_args()
	dict(falls=cmd_falls, select_k=cmd_select_k, run=cmd_run, summarize=cmd_summarize)[a.cmd](a)
