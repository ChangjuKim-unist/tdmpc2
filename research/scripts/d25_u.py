"""Design 25 §12: registered verdict U on walker delay seeds 33-48 (per-seed episode returns copied from gpu1 / gpu4).
Usage: python3 research/scripts/d25_u.py [results dir]"""
import json, os, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'results', 'd25')
from scipy import stats
o = json.load(open(D + '/delay_exact_consensus_per_seed.json')); d = json.load(open(D + '/delay_arms_per_seed.json'))
seeds = sorted(d)
assert seeds == sorted(o) and len(seeds) == 16
m = {k: np.array([np.mean(d[s][k]) for s in seeds]) for k in ('PRE', 'BASE', 'AB', 'GATE')}
m['ORA'] = np.array([np.mean(o[s]['eps']) for s in seeds])
def iv(x):
    n = len(x); h = stats.t.ppf(1 - 0.025 / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h
for k, v in m.items():
    print(k, 'mean %.1f' % v.mean(), 'sd across seeds %.1f' % v.std(ddof=1))
u = (m['GATE'] - m['BASE']) - 0.5 * (m['ORA'] - m['BASE'])
print('U  %.1f [%.1f, %.1f]' % iv(u))
print('ORA-BASE %.1f [%.1f, %.1f]' % iv(m['ORA'] - m['BASE']))
print('GATE-BASE %.1f [%.1f, %.1f]' % iv(m['GATE'] - m['BASE']))
print('closed (ratio of seed means) GATE %.3f  AB %.3f' % ((m['GATE'] - m['BASE']).mean() / (m['ORA'] - m['BASE']).mean(), (m['AB'] - m['BASE']).mean() / (m['ORA'] - m['BASE']).mean()))
# ratio bootstrap interval over seeds (reported, not the verdict)
rs = np.random.RandomState(0); idx = rs.randint(0, 16, (10000, 16))
bs = (m['GATE'] - m['BASE'])[idx].mean(1) / (m['ORA'] - m['BASE'])[idx].mean(1)
print('closed bootstrap 97.5%% [%.3f, %.3f]' % tuple(np.percentile(bs, [1.25, 98.75])))
# within-seed episode SD per arm (mean over seeds), and SD of the per-seed mean implied
for k in ('PRE', 'BASE', 'AB', 'GATE'):
    sd = np.mean([np.std(d[s][k], ddof=1) for s in seeds]); print(k, 'within-seed episode sd %.1f (n=20) -> se of seed mean %.1f' % (sd, sd / np.sqrt(20)))
sd = np.mean([np.std(o[s]['eps'], ddof=1) for s in seeds]); print('ORA within-seed episode sd %.1f (n=2) -> se of seed mean %.1f' % (sd, sd / np.sqrt(2)))
print('sd of u across seeds %.1f' % u.std(ddof=1))
print('ORA falls', np.mean([o[s]['falls'] for s in seeds]))
