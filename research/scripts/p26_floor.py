"""Unregistered offline diagnostic (2026-12-02): is the 'error floor' of the adapted latent dynamics at the level of the pretrained
model's in-distribution error? No new rollouts. For each design-21 cell and seeds 1-4:
  PRE on nominal episodes (d24 nominal_{task}.npz)        = in-distribution level of the pretrained model
  PRE / BASE on this seed's shifted evaluation episodes   (design 21 done.json 'error', all windows)
  BASE on nominal episodes                                 = what fine-tuning costs in the source domain
Usage (gpu1): GPU=0 research/scripts/td.sh research/scripts/p26_floor.py
"""
import json
import numpy as np
import torch
from d01 import cell_parts
from d07 import fresh
from d16 import make16
from d21 import CELLS, window_error

D21, D24 = '/mnt/newssd/cjkim/td/d21', '/mnt/newssd/cjkim/td/d24'
out = {}
for cell in CELLS:
	task, _ = cell_parts(cell)
	cfg, env, agent0, _ = make16(task)
	nom = np.load(f'{D24}/nominal_{task}.npz')
	pre_nom = window_error(agent0.model, agent0.model._dynamics, None, cfg, nom['obs'], nom['act'])['all']
	rows = []
	for s in range(1, 5):
		f = f'{D21}/{cell}/s{s:02d}'
		r = json.load(open(f'{f}/done.json'))
		sd = torch.load(f'{f}/models.pt', map_location='cuda')
		ag = fresh(cfg)
		ag.model._dynamics.load_state_dict(sd['BASE'])
		base_nom = window_error(ag.model, ag.model._dynamics, None, cfg, nom['obs'], nom['act'])['all']
		rows.append(dict(pre_shift=r['error']['PRE']['all'], base_shift=r['error']['BASE']['all'], base_nom=base_nom))
	m = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
	out[cell] = dict(pre_nom=pre_nom, **m)
	print(f'{cell}: PRE nominal {pre_nom:.5f} | shift: PRE {m["pre_shift"]:.5f}, BASE {m["base_shift"]:.5f} '
		  f'(BASE/PRE-nominal = {m["base_shift"] / pre_nom:.1f}x) | BASE nominal {m["base_nom"]:.5f} ({m["base_nom"] / pre_nom:.1f}x)', flush=True)
json.dump(out, open('/mnt/newssd/cjkim/td/p26_floor.json', 'w'), indent=1)
