"""Exploratory check: does the missing description component change the RQ3 result?
SURS averages five components for scenarios with rewritten descriptions and four for the others.
Run from the repository root:  python analysis/surs_common_components.py"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
OUT = Path(__file__).resolve().parents[1] / 'results'; rd = lambda p: pd.read_csv(p)
s = rd(OUT / 'surs_full_precision.csv').set_index('test_id'); h = rd(OUT / 'human_scenario_alignment.csv').set_index('test_id')
d = s.loc[h.index].copy(); d['error'] = h.abs_error_primary; d['decisiveness'] = h.human_consensus
four = ['R_order', 'R_repeat', 'R_model', 'R_persona']; d['SURS_4'] = d[four].mean(axis=1); has = d.R_prompt.notna()
assert len(d) == 23 and has.sum() == 5 and np.allclose(d.SURS, d[four + ['R_prompt']].mean(axis=1), atol=1e-9)
tier = lambda x: np.where(x >= .8, 'High', np.where(x >= .6, 'Moderate', 'Low'))
rng = np.random.default_rng(20261228); idx = rng.integers(0, 23, (10000, 23)); rows = []
def add(name, a, b, boot=True):
    a, b = np.asarray(a, float), np.asarray(b, float); r, p = stats.pearsonr(a, b); z = 1.959964 / np.sqrt(len(a) - 3); rho, prho = stats.spearmanr(a, b)
    q = [np.nan, np.nan]
    if boot:
        A, B = a[idx], b[idx]; A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True); q = np.nanpercentile((A * B).sum(1) / np.sqrt((A**2).sum(1) * (B**2).sum(1)), [2.5, 97.5])
    rows.append(dict(analysis=name, n=len(a), pearson_r=r, fisher_low=np.tanh(np.arctanh(r) - z), fisher_high=np.tanh(np.arctanh(r) + z), p=p, scenario_band_low=q[0], scenario_band_high=q[1], spearman=rho, spearman_p=prho))
add('error, published SURS', d.SURS, d.error); add('error, four common components', d.SURS_4, d.error)
add('error, only scenarios without rewritten descriptions', d.SURS[~has], d.error[~has], False)
add('decisiveness, published SURS', d.SURS, d.decisiveness); add('decisiveness, four common components', d.SURS_4, d.decisiveness)
out = pd.DataFrame(rows); out.to_csv(OUT / 'surs_common_components.csv', index=False, lineterminator='\n')
print(out.round(3).to_string()); d['tier5'], d['tier4'] = tier(d.SURS), tier(d.SURS_4)
print(d.loc[has, ['R_prompt', 'SURS', 'SURS_4', 'tier5', 'tier4', 'error']].round(3)); print('tier changes', d.index[d.tier5 != d.tier4].tolist())
print(d.groupby('tier4').error.agg(['size', 'mean']).round(3), d.sort_values('error').tail(3)[['error', 'tier4', 'SURS_4']])
for c in ('SURS', 'SURS_4'):
    loo = pd.Series({t: stats.pearsonr(d[c].drop(t), d.error.drop(t))[0] for t in d.index}); print(c, 'leave-one-out r', loo.round(3).agg(['min', 'max']).to_dict(), 'lowest without', loo.idxmin(), 'p', round(stats.pearsonr(d[c].drop(loo.idxmin()), d.error.drop(loo.idxmin()))[1], 3))
print('LLM decisiveness vs SURS_4, error', round(stats.pearsonr(d.SURS_4, (2 * h.P_A_primary - 1).abs())[0], 3), round(stats.pearsonr(d.error, (2 * h.P_A_primary - 1).abs())[0], 3))
