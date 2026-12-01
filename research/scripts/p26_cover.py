"""Unregistered diagnostic (2026-12-02): how narrow is the pretrained world model? Nominal simulator only, pretrained model only.
Per task, 4 episodes of the unadapted planner with design 22's random-action bursts (10 random steps every 50) and compare the
pretrained model's 3-step latent error on (a) plain nominal episodes (d24 nominal npz), (b) burst episodes: all windows,
(c) burst episodes: windows that start inside or right after a burst, (d) windows that start in a fallen state.
Usage (gpu1): GPU=0 research/scripts/td.sh research/scripts/p26_cover.py
"""
import json
import numpy as np
import torch
from d16 import make16
from d21 import window_error
from d22 import BURST_EVERY, BURST_LEN, gen_ep

out = {}
for task in ('walker-run', 'quadruped-run'):
	cfg, env, agent0, sh = make16(task)
	sh.set('nominal')
	nom = np.load(f'/mnt/newssd/cjkim/td/d24/nominal_{task}.npz')
	plain = window_error(agent0.model, agent0.model._dynamics, None, cfg, nom['obs'], nom['act'])['all']
	rng = np.random.RandomState(9000)
	eps = [gen_ep(agent0, env, True, rng) for _ in range(4)]
	obs = np.stack([e['obs'] for e in eps]); act = np.stack([e['act'] for e in eps]); rew = np.stack([e['rew'] for e in eps])
	T = act.shape[1]
	t = np.arange(T)
	in_burst = ((t % BURST_EVERY < BURST_LEN + 5) & (t >= BURST_EVERY))[None].repeat(len(eps), 0)
	allw = window_error(agent0.model, agent0.model._dynamics, None, cfg, obs, act, in_burst)
	low = (rew < np.quantile(nom['rew'], 0.05))                               # proxy for off-gait states: reward below the nominal 5 % quantile
	loww = window_error(agent0.model, agent0.model._dynamics, None, cfg, obs, act, low)
	out[task] = dict(plain=plain, burst_all=allw['all'], near_burst=allw['fallen'], low_reward=loww['fallen'], low_frac=float(low.mean()),
					 ret_plain=float(nom['rew'].sum(1).mean()), ret_burst=float(rew.sum(1).mean()))
	print(task, {k: round(v, 5) for k, v in out[task].items()}, 'ratios near_burst/plain %.1f low_reward/plain %.1f' % (allw['fallen'] / plain, loww['fallen'] / plain), flush=True)
json.dump(out, open('/mnt/newssd/cjkim/td/p26_cover.json', 'w'), indent=1)
