"""Design 19 (research/docs/design19_getup_handover_ko.md): the learner always acts; when it has lain fallen for k consecutive steps the
frozen pretrained agent takes over inside the episode, and hands back after m = 2k consecutive upright steps.

Online fine-tuning of every component as design 13 / 18's RAW (one update per environment step after a 5,000-step seed phase run by the
pretrained agent). Arms, all run with this script:
  GETUP  takeover as above; the transition on which the takeover fires is stored with terminated = 1, so the learner's TD target does not
         bootstrap through the frozen agent's get-up (the official TD target uses the buffer's terminated flag whatever cfg.episodic is;
         episodic stays false, so the planner and the termination head are untouched)
  FREE   the same takeover, every transition stored with terminated = 0
  RAW    no takeover (k = None)
Every executed transition, whoever acted, goes into the learner's buffer, cut into segments at each takeover and handback (see episode()).

Commands (from ~/tdmpc2 on gpu1, or with td4.sh on gpu4):
  falls     --cell C            fall-length measurement for C1, C2 (frozen agent and design 13 RAW checkpoints; no design-19 run is used)
  getup     --cell C --k K      C3: collapsed design 13 checkpoints act with the takeover rule; does the frozen agent get them up
  select_k                      the registered k rule (§3) on the measurement files -> {out}/k.json
  run       --cell C --arm RAW|GETUP|FREE --seed S [--k K --m M] [--check]   (k, m default to {out}/k.json)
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
CELLS = ['quadruped-run__motor_0.35', 'walker-run__friction_0.15']
SHORT = {'quadruped-run__motor_0.35': 'quadruped 모터', 'walker-run__friction_0.15': 'walker 마찰'}
ARMS = ['RAW', 'GETUP', 'FREE']
ANAME = {'RAW': 'RAW (늘 학습자)', 'GETUP': '일으켜 세우기 + 끝 처리', 'FREE': '일으켜 세우기만'}
SEEDS = (1, 2, 3, 4, 5)
K_GRID = (3, 5, 10, 15, 20, 30)
C1_MAX, C2_MIN, C3_MIN = 0.2, 0.5, 0.8                                      # §3 rule
GETUP_WIN = 50                                                              # §3 C3: steps allowed for the frozen agent to get up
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
	table = {c: {k: {**k_stats(D[c], k), **c3_stats(json.load(open(f'{a.out_root}/getup_{c}_k{k}.json')))} for k in K_GRID} for c in CELLS}
	good = lambda k, key, test: all(test(table[c][k][key]) for c in CELLS)
	c3ok = [k for k in K_GRID if good(k, 'c3', lambda v: v >= C3_MIN)]          # nan (no uncensored takeover) fails
	if not c3ok:
		k, how = None, 'gate: no k met C3 in both conditions; the main experiment is not run'
	else:
		ok = [k for k in c3ok if good(k, 'c1', lambda v: v <= C1_MAX) and good(k, 'c2', lambda v: v >= C2_MIN)]
		c1ok = [k for k in c3ok if good(k, 'c1', lambda v: v <= C1_MAX)]
		if ok:
			k, how = ok[0], 'C1, C2, C3 in both conditions'
		elif c1ok:
			k, how = c1ok[0], 'C1 and C3 (no k met C2 as well)'
		else:
			k, how = c3ok[-1], 'C3 only (no k met C1 as well); largest such k'
	res = dict(k=k, m=(2 * k if k else None), how=how, table={c: {str(kk): v for kk, v in t.items()} for c, t in table.items()})
	for c in CELLS:
		print(c, f'(normal falls {table[c][K_GRID[0]]["n_normal"]}, collapsed falls {table[c][K_GRID[0]]["n_coll"]})')
		for kk, v in table[c].items():
			print(f'  k{kk}: C1 {v["c1"]:.2f}  C2 {v["c2"]:.2f}  C3 {v["c3"]:.2f} (takeovers {v["n"]}, never up {v["never_up"]:.2f}, up median {v["up_median"]:.0f}, p90 {v["up_p90"]:.0f})')
	print('chosen', res['k'], res['m'], how)
	dump(f'{a.out_root}/k.json', res)


# ----------------------------------------------------------------------------- training run

def episode(learner, frozen, buffer, env, domain, step, seed_steps, k, m, terminal, seed_phase, learn=True):
	"""One training episode. Seed phase: the frozen (= pretrained) agent acts throughout. Otherwise the learner acts, the frozen agent takes
	over after k consecutive fallen steps and hands back after m consecutive upright steps (k = None: never, the RAW arm). The learner
	updates once per step after the seed phase (learn=False: no update, for the §3 get-up measurement).
	The stored data is cut into segments at every takeover and handback: each segment is added to the buffer as its own episode (it starts
	with an observation-only entry, as the official trainer's episodes do), so no sampled training slice (horizon + 1 entries, same
	episode id) crosses a switch; the takeover transition is the last transition of the learner's segment. Segments shorter than
	horizon + 1 entries are never sampled (SliceSampler strict_length=True); their transitions are lost to training and are counted."""
	p = phys_of(env)
	K = k if k is not None else 10 ** 9
	obs, done, t = env.reset(), False, 0
	segs, cur, acts, av, ctrl_log, sw_idx, tk = [], [to_td(env, obs)], [], [], [], [], []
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
		cut = False
		if not seed_phase:
			if ctrl == 'L':
				run_f = run_f + 1 if f else 0
				if run_f >= K:
					ctrl, new_seg, run_u, cut = 'F', True, 0, True
					takeovers += 1
					sw_idx.append(t - 1)
					tk.append(dict(t=t, up=None, back=None))
					if terminal:
						td['terminated'][0] = 1.0
			else:
				run_u = run_u + 1 if not f else 0
				if not f and tk[-1]['up'] is None:
					tk[-1]['up'] = t - tk[-1]['t']                          # steps from takeover to the first upright step
				if run_u >= m:
					ctrl, new_seg, run_f, cut = 'L', True, 0, True
					handbacks += 1
					sw_idx.append(t - 1)
					tk[-1]['back'] = t - tk[-1]['t']
		cur.append(td)
		if cut:
			segs.append(cur)
			cur = [to_td(env, obs)]
		av.append(angvel(domain, p))
		acts.append(a.numpy())
		if learn and step >= seed_steps and buffer.num_eps > 0:
			last = learner.update(buffer)
		step += 1
	if len(cur) > 1:
		segs.append(cur)
	H1 = learner.cfg.horizon + 1
	A = np.asarray(acts)
	d2 = ((A[2:] - 2 * A[1:-1] + A[:-2]) ** 2).sum(1)
	near = sorted({j for i in sw_idx for j in range(max(0, i - WIN - 1), min(len(d2), i + WIN))})
	m_ = dict(ret=R_, T=t, falls=falls, fallen_frac=fsteps / t, fallen_steps=fsteps, smooth=float(d2.mean()),
			  effort=float((A ** 2).sum(1).mean()), angvel_rms=float(np.sqrt(np.mean(np.square(av)))),
			  takeovers=takeovers, handbacks=handbacks, frozen_steps=int(sum(c == 'F' for c in ctrl_log)),
			  smooth_switch=(float(d2[near].mean()) if near else None), segments=len(segs),
			  short_segments=sum(len(s) < H1 for s in segs), lost_transitions=sum(len(s) - 1 for s in segs if len(s) < H1),
			  tk=[[x['t'], x['up'], x['back']] for x in tk])
	return m_, [torch.cat(s) for s in segs], step, last


# ----------------------------------------------------------------------------- §3 C3: does the frozen agent get the collapsed learner up

def cmd_getup(a):
	"""Collapsed design-13 checkpoints act (fixed, no update) with the §2 takeover rule at k, m = 2k; records per takeover the steps to the
	first upright step and to the handback."""
	task, cond = cell_parts(a.cell)
	cfg, env, learner = make(task, compile_=False, seed=1)
	frozen = fresh(cfg)
	domain = domain_of(task)
	Shifter(phys_of(env)).set(cond)
	lab = labels(a.cell)
	out = dict(cell=a.cell, k=a.k, m=2 * a.k, ckpts={})
	for s in D13_SEEDS:
		for st in D13_STEPS:
			if lab[s, st]['label'] != 'collapsed':
				continue
			learner.load(ckpt(s, st, a.cell))
			reseed_env(env, 6300 + 10 * s + st // 10000)                    # the same starting states for every k
			eps = []
			for _ in range(a.eps):
				m_ = episode(learner, frozen, None, env, domain, 0, 0, a.k, 2 * a.k, False, False, learn=False)[0]
				eps.append(dict(T=m_['T'], ret=m_['ret'], fallen_steps=m_['fallen_steps'], tk=m_['tk']))
			out['ckpts'][f'{s}_{st}'] = eps
			print(a.cell, a.k, s, st, [(round(e['ret']), len(e['tk'])) for e in eps], flush=True)
	dump(f'{a.out_root}/getup_{a.cell}_k{a.k}.json', out)


def c3_stats(d):
	"""Takeovers with at least GETUP_WIN + m steps left in the episode; success = handback within GETUP_WIN + m steps of the takeover."""
	m = d['m']
	n, ok, ups, never = 0, 0, [], 0
	for eps in d['ckpts'].values():
		for e in eps:
			for t, up, back in e['tk']:
				if e['T'] - t < GETUP_WIN + m:
					continue
				n += 1
				ok += int(back is not None and back <= GETUP_WIN + m)
				never += int(up is None)
				if up is not None:
					ups.append(up)
	return dict(c3=ok / n if n else float('nan'), n=n, never_up=never / n if n else float('nan'),
				up_median=float(np.median(ups)) if ups else float('nan'), up_p90=float(np.percentile(ups, 90)) if ups else float('nan'))


@torch.no_grad()
def buffer_checks(learner, buffer, n_batches=300):
	"""Smoke-test checks (§10): (1) no sampled slice crosses a segment, NaN actions only at a slice's first entry, terminated = 1 only on a
	slice's last transition; (2) every sampled episode has at least horizon + 1 entries; (3) on batches from the official sampler, the
	official TD target equals the reward exactly where terminated = 1 and differs elsewhere."""
	H1 = learner.cfg.horizon + 1
	st = buffer._buffer.storage
	ep_all = st[:len(st)]['episode'].reshape(-1)
	lens = torch.bincount(ep_all)
	bad_cross = bad_nan = bad_term = short = n_term = 0
	for _ in range(n_batches):
		td = buffer._buffer.sample().view(-1, H1)
		ep = td['episode'].reshape(td.shape[0], H1)
		bad_cross += int((ep != ep[:, :1]).any(1).sum())
		nan = torch.isnan(td['action']).any(-1)
		bad_nan += int(nan[:, 1:].sum())
		term = td['terminated'].reshape(td.shape[0], H1) > 0.5
		bad_term += int(term[:, 1:H1 - 1].sum())                           # entries 1..H-1: a takeover there would mean a crossing
		n_term += int(term[:, H1 - 1].sum())
		short += int((lens[ep[:, 0]] < H1).sum())
	eq = ne_term = n_t = n_0 = 0
	for _ in range(50):
		obs, action, reward, terminated, task = buffer.sample()
		next_z = learner.model.encode(obs[1:], task)
		tdt = learner._td_target(next_z, reward, terminated, task)
		t1 = terminated > 0.5
		n_t += int(t1.sum())
		n_0 += int((~t1).sum())
		eq += int((tdt[t1] == reward[t1]).sum())
		ne_term += int((tdt[~t1] != reward[~t1]).sum())
	return dict(slices=n_batches * buffer.cfg.batch_size, crossing_slices=bad_cross, nan_action_not_first=bad_nan,
				terminated_not_last=bad_term, terminated_last=n_term, short_episode_slices=short,
				episodes=int(len(lens)), short_episodes=int((lens < H1).sum()),
				td_terminal_entries=n_t, td_terminal_equal_reward=eq, td_nonterminal_entries=n_0, td_nonterminal_differ=ne_term)


def cmd_run(a):
	task, cond = cell_parts(a.cell)
	folder = f'{a.out_root}/{a.cell}/{a.arm}_s{a.seed}'
	if os.path.exists(f'{folder}/final.pt'):
		return
	if a.arm == 'RAW':
		a.k, a.m = None, None
	elif a.k is None:
		kj = json.load(open(f'{a.out_root}/k.json'))
		assert kj['k'] is not None, 'k.json: the C3 gate failed; the main experiment is not run'
		a.k, a.m = kj['k'], kj['m']
	os.makedirs(folder, exist_ok=True)
	cfg, env, learner = make(task, compile_=True, seed=a.seed)
	fcfg = copy.copy(cfg)
	fcfg.compile = False
	frozen = fresh(fcfg)                                                    # the pretrained agent, never updated (built in every arm)
	cfg.steps = a.steps + a.seed_steps
	cfg.buffer_size = int(1.3 * cfg.steps) + 1000                          # room for the observation-only entry that starts each segment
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
		m_, tds, step, last = episode(learner, frozen, buffer, env, domain, step, a.seed_steps, a.k, a.m, a.arm == 'GETUP', seed_phase)
		for td in tds:
			buffer.add(td)
		log['train'].append(dict(start=start, step=step, role='seed' if seed_phase else 'learner', **m_, **{k: float(v) for k, v in last.items()}))
		if len(log['train']) % 20 == 0:
			tr = log['train'][-20:]
			print(a.cell, a.arm, a.seed, 'train', step, round(float(np.mean([x['ret'] for x in tr])), 1), 'takeovers', sum(x['takeovers'] for x in tr),
				  'frozen steps', sum(x['frozen_steps'] for x in tr), 'lost', sum(x['lost_transitions'] for x in tr),
				  f'{step / (time.time() - t0):.1f} steps/s', f'{torch.cuda.max_memory_allocated() / 1e9:.2f} GB', flush=True)
	evaluate()
	if a.check:
		log['checks'] = buffer_checks(learner, buffer)
		print('checks', log['checks'], flush=True)
	learner.save(f'{folder}/final.pt')
	log['seconds'] = time.time() - t0
	dump(f'{folder}/log.json', log)
	print(a.cell, a.arm, a.seed, 'done', flush=True)


# ----------------------------------------------------------------------------- summary (registered analysis, design 19 §5)

def log_path(root, cell, arm, s):
	return f'{root}/{cell}/{arm}_s{s}/log.json'


def run_stats(g):
	tr = g['train']
	ev = g['evals']
	upd = [t for t in tr if t['role'] != 'seed']
	first = [t for t in upd if t['start'] < 25_000]
	lastw = [t for t in upd if t['start'] >= 85_000]
	sw = [t['smooth_switch'] for t in upd if t.get('smooth_switch') is not None]
	blocks = []
	for b in range(10):                                                     # takeovers per training episode in 10k-step blocks after the seed phase
		xs = [t['takeovers'] for t in upd if 5_000 + 10_000 * b <= t['start'] < 15_000 + 10_000 * b]
		blocks.append(float(np.mean(xs)) if xs else float('nan'))
	return dict(cum_fallen=int(sum(t['fallen_steps'] for t in tr)), end=float(np.mean([e['ret'] for e in ev[-3:]])),
				end_fallen=float(np.mean([e['fallen_frac'] for e in ev[-3:]])), end_effort=float(np.mean([e['effort'] for e in ev[-3:]])),
				min_eval=float(min(e['ret'] for e in ev)),
				takeovers=int(sum(t['takeovers'] for t in upd)), takeovers_first=int(sum(t['takeovers'] for t in first)),
				takeovers_last=int(sum(t['takeovers'] for t in lastw)), takeover_blocks=blocks,
				frozen_share=float(sum(t['frozen_steps'] for t in upd) / max(1, sum(t['step'] - t['start'] for t in upd))),
				lost_share=float(sum(t['lost_transitions'] for t in upd) / max(1, sum(t['step'] - t['start'] for t in upd))),
				learner_falls_last=float(np.mean([t['falls'] for t in lastw])) if lastw else float('nan'),
				train_ret=float(np.mean([t['ret'] for t in upd])), smooth=float(np.mean([t['smooth'] for t in upd])),
				smooth_switch=float(np.mean(sw)) if sw else float('nan'), effort=float(np.mean([t['effort'] for t in upd])),
				angvel=float(np.mean([t['angvel_rms'] for t in upd])))


def u_stat(x, y):
	"""Mann-Whitney count of (x_i, y_j) pairs with x_i < y_j (ties 1/2)."""
	return sum(1.0 if a < b else 0.5 if a == b else 0.0 for a in x for b in y)


def strat_rank_p(groups):
	"""Exact one-sided p of the stratified rank test (§5 auxiliary): statistic = sum over conditions of U(GETUP < RAW); null = within each
	condition, every split of the pooled 10 values into 5 + 5 is equally likely; conditions independent."""
	import itertools
	from collections import Counter
	obs, dist = 0.0, Counter({0.0: 1.0})
	for x, y in groups:
		obs += u_stat(x, y)
		pool = list(x) + list(y)
		c = Counter()
		for idx in itertools.combinations(range(len(pool)), len(x)):
			xs = [pool[i] for i in idx]
			ys = [pool[i] for i in range(len(pool)) if i not in idx]
			c[u_stat(xs, ys)] += 1
		tot = sum(c.values())
		new = Counter()
		for a_, pa in dist.items():
			for b_, pb in c.items():
				new[a_ + b_] += pa * pb / tot
		dist = new
	return obs, float(sum(p for v, p in dist.items() if v >= obs - 1e-9))


def cmd_summarize(a):
	L, S, R_ = ['# 설계 19 결과 요약 (자동 생성, `d19.py summarize`)\n'], {}, {}
	L.append('넘어진 시간 누적 = 학습 에피소드 전체(처음 5,000 스텝 포함)에서 누가 움직였든 넘어져 있던 스텝 수의 합(넘겨받기 전 k 스텝과 얼린 agent가 일으키는 동안 포함). '
			 '끝점 = 학습자 단독 평가(10 에피소드)의 마지막 세 번 평균. 세 팔 모두 이 설계에서 새로 돌린 실행이다.\n')
	for cell in CELLS:
		for arm in ARMS:
			for s in SEEDS:
				f = log_path(a.out_root, cell, arm, s)
				if os.path.exists(os.path.dirname(f) + '/final.pt'):
					R_[cell, arm, s] = run_stats(json.load(open(f)))
	for cell in CELLS:
		L.append(f'\n## {SHORT[cell]}\n')
		L.append('| 팔 | seed | 넘어진 시간 누적 | 끝점 | 끝점 넘어져 있는 시간 | 끝점 노력 | 평가 최저 | 넘겨받기 (전체 / 처음 2만 / 마지막 2만) | 얼린 agent가 움직인 스텝 비율 | 학습에 못 쓴 전이 비율 |')
		L.append('|---|---|---|---|---|---|---|---|---|---|')
		for arm in ARMS:
			for s in SEEDS:
				r = R_.get((cell, arm, s))
				if r is None:
					continue
				L.append(f'| {ANAME[arm]} | {s} | {r["cum_fallen"]:,} | {r["end"]:.0f} | {r["end_fallen"]:.3f} | {r["end_effort"]:.2f} | {r["min_eval"]:.0f} | '
						 f'{r["takeovers"]} / {r["takeovers_first"]} / {r["takeovers_last"]} | {r["frozen_share"]:.3f} | {r["lost_share"]:.4f} |')
	pairs = [(c, s) for c in CELLS for s in SEEDS if (c, 'GETUP', s) in R_ and (c, 'RAW', s) in R_]
	lower = [R_[c, 'GETUP', s]['cum_fallen'] < R_[c, 'RAW', s]['cum_fallen'] for c, s in pairs]
	verdict = f'미완 (짝 {len(pairs)} / 10)' if len(pairs) < 10 else ('통과' if sum(lower) >= 9 else '아님')
	S['primary'] = dict(pairs=len(pairs), lower=int(sum(lower)), verdict=verdict)
	L.append('\n## 주 판정: 일으켜 세우기 + 끝 처리의 넘어진 시간 누적이 RAW보다 낮은가 (같은 조건·같은 seed 번호 짝 10개, 9개 이상이면 통과)\n')
	L.append(f'- 낮은 짝 {sum(lower)} / {len(pairs)} → **{verdict}**')
	for cell in CELLS:
		lc = [R_[cell, 'GETUP', s]['cum_fallen'] < R_[cell, 'RAW', s]['cum_fallen'] for s in SEEDS if (cell, 'GETUP', s) in R_ and (cell, 'RAW', s) in R_]
		L.append(f'- {SHORT[cell]}: 낮은 짝 {sum(lc)} / {len(lc)}')
	L.append('\n## 보조: 조건별 순위 검정 (보고만, 짝짓지 않음, 한쪽)\n')
	groups = []
	for cell in CELLS:
		x = [R_[cell, 'GETUP', s]['cum_fallen'] for s in SEEDS if (cell, 'GETUP', s) in R_]
		y = [R_[cell, 'RAW', s]['cum_fallen'] for s in SEEDS if (cell, 'RAW', s) in R_]
		if x and y:
			u, pc = strat_rank_p([(x, y)])
			L.append(f'- {SHORT[cell]}: U(본 방법 < RAW) = {u:.1f} / {len(x) * len(y)}, p = {pc:.4f}')
			groups.append((x, y))
	if len(groups) == 2:
		u, p_ = strat_rank_p(groups)
		S['strat_rank'] = dict(U=u, p=p_)
		L.append(f'- 두 조건 합침: U 합 = {u:.1f} / {sum(len(x) * len(y) for x, y in groups)}, p = {p_:.4f}')
	L.append('\n## 보조 비교 (보고만, 같은 조건·seed 짝의 차이)\n')
	L.append('| 비교 | 답하는 질문 | 넘어진 시간 누적 차이 (짝별) | 끝점 차이 (짝별) | 끝점 노력 차이 (짝별) | 마지막 2만 스텝 학습 에피소드당 넘어짐 사건 차이 (짝별) |')
	L.append('|---|---|---|---|---|---|')
	for x, y, q in (('GETUP', 'RAW', '방법 전체의 효과'), ('GETUP', 'FREE', '끝 처리가 무엇을 더하는가 (넘겨받기에 기대는가)'), ('FREE', 'RAW', '넘겨받기만의 효과')):
		ps = [(c, s) for c in CELLS for s in SEEDS if (c, x, s) in R_ and (c, y, s) in R_]
		ks = ('cum_fallen', 'end', 'end_effort', 'learner_falls_last')
		S[f'{x}-{y}'] = {k: [R_[c, x, s][k] - R_[c, y, s][k] for c, s in ps] for k in ks}
		fm = {'cum_fallen': '{:+,.0f}', 'end': '{:+,.0f}', 'end_effort': '{:+.2f}', 'learner_falls_last': '{:+.2f}'}
		L.append(f'| {ANAME[x]} − {ANAME[y]} | {q} | ' + ' | '.join(', '.join(fm[k].format(v) for v in S[f'{x}-{y}'][k]) or '–' for k in ks) + ' |')
	L.append('\n## 보조: 학습 에피소드당 넘겨받기 횟수의 시간 곡선 (조건별 seed 평균, update 시작 뒤 1만 스텝 구간)\n')
	L.append('| 조건 | 팔 | ' + ' | '.join(f'{b + 1}' for b in range(10)) + ' |')
	L.append('|---|---|' + '---|' * 10)
	for cell in CELLS:
		for arm in ('GETUP', 'FREE'):
			rs = [R_[cell, arm, s]['takeover_blocks'] for s in SEEDS if (cell, arm, s) in R_]
			if rs:
				L.append(f'| {SHORT[cell]} | {ANAME[arm]} | ' + ' | '.join(f'{v:.2f}' for v in np.nanmean(np.array(rs, dtype=float), 0)) + ' |')
	L.append('\n## 동작 품질 (조건별 seed 평균, 학습 에피소드; 끝점 노력은 학습자 단독 평가)\n')
	L.append('| 조건 | 팔 | 부드러움 | 전환 둘레 부드러움 | 노력 | 끝점 노력 | 흔들림 |')
	L.append('|---|---|---|---|---|---|---|')
	for cell in CELLS:
		for arm in ARMS:
			rs = [R_[cell, arm, s] for s in SEEDS if (cell, arm, s) in R_]
			if rs:
				L.append(f'| {SHORT[cell]} | {ANAME[arm]} | {np.mean([r["smooth"] for r in rs]):.2f} | {np.nanmean([r["smooth_switch"] for r in rs]) if arm != "RAW" else float("nan"):.2f} | '
						 f'{np.mean([r["effort"] for r in rs]):.2f} | {np.mean([r["end_effort"] for r in rs]):.2f} | {np.mean([r["angvel"] for r in rs]):.2f} |')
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
	p = sub.add_parser('getup')
	p.add_argument('--cell', choices=CELLS, required=True)
	p.add_argument('--k', type=int, choices=K_GRID, required=True)
	p.add_argument('--eps', type=int, default=2)
	p.add_argument('--out_root', default=OUT)
	p = sub.add_parser('select_k')
	p.add_argument('--out_root', default=OUT)
	p = sub.add_parser('run')
	p.add_argument('--cell', choices=CELLS, required=True)
	p.add_argument('--arm', choices=ARMS, required=True)
	p.add_argument('--seed', type=int, default=1)
	p.add_argument('--k', type=int, default=None)                           # default: the registered value in {out_root}/k.json
	p.add_argument('--m', type=int, default=None)
	p.add_argument('--steps', type=int, default=100_000)
	p.add_argument('--seed_steps', type=int, default=5_000)
	p.add_argument('--eval_freq', type=int, default=10_000)
	p.add_argument('--eval_eps', type=int, default=10)
	p.add_argument('--check', action='store_true')                         # smoke test: buffer and TD-target checks at the end
	p.add_argument('--out_root', default=OUT)
	p = sub.add_parser('summarize')
	p.add_argument('--out_root', default=OUT)
	p.add_argument('--res_dir', default=f'{OUT}/res')
	a = ap.parse_args()
	dict(falls=cmd_falls, getup=cmd_getup, select_k=cmd_select_k, run=cmd_run, summarize=cmd_summarize)[a.cmd](a)
