"""Direct LLM-human comparison, SURS as an error flag, and participant-removal bounds.

Exploratory. Uses the tables written by main_analysis.py; makes no API calls.
Run from the repository root:  python analysis/human_comparison.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
SEED, B, N_PEOPLE = 20261228, 10_000, 80

h = pd.read_csv(OUT / 'human_scenario_alignment.csv')
calls = pd.read_csv(ROOT / 'data' / 'llm_calls.csv')
L, S = h.P_A_primary.to_numpy(), h.SURS.to_numpy()
k = h.human_A_rate.to_numpy() * N_PEOPLE
assert np.allclose(k, k.round()), 'every human rate must be a multiple of 1/80'
k = k.round(); H = k / N_PEOPLE; n = len(h)
ix = np.random.default_rng(SEED).integers(0, n, (B, n))

def pear(x, y): return np.corrcoef(x, y)[0, 1]
def centred(x, y): x, y = x - .5, y - .5; return (x @ y) / np.sqrt((x @ x) * (y @ y))   # invariant to A/B coding
def slope(x, y): x, y = x - .5, y - .5; return (x @ y) / (x @ x)
def boot(f): return np.percentile([f(i) for i in ix], [2.5, 97.5])

rows = []
def add(name, est, band, p=np.nan, note=''):
    rows.append(dict(statistic=name, estimate=est, scenario_band_low=band[0], scenario_band_high=band[1], two_sided_p=p, note=note))
r = stats.pearsonr(L, H); ci = r.confidence_interval()
add('pearson_llm_human_rate', r.statistic, boot(lambda i: pear(L[i], H[i])), r.pvalue, f'Fisher 95% CI [{ci.low:.4f}, {ci.high:.4f}]')
sp = stats.spearmanr(L, H); add('spearman_llm_human_rate', sp.statistic, boot(lambda i: stats.spearmanr(L[i], H[i])[0]), sp.pvalue)
add('coding_invariant_association', centred(L, H), boot(lambda i: centred(L[i], H[i])))
err = np.abs(L - H); base = np.abs(H - .5)
add('mae_llm', err.mean(), boot(lambda i: err[i].mean()))
add('mae_constant_half', base.mean(), boot(lambda i: base[i].mean()))
add('mae_llm_minus_constant_half', (err - base).mean(), boot(lambda i: (err - base)[i].mean()))
dl, dh = np.abs(2 * L - 1), np.abs(2 * H - 1)
add('mean_decisiveness_llm', dl.mean(), boot(lambda i: dl[i].mean()))
add('mean_decisiveness_human', dh.mean(), boot(lambda i: dh[i].mean()))
add('mean_decisiveness_difference', (dl - dh).mean(), boot(lambda i: (dl - dh)[i].mean()), note=f'LLM more extreme in {int((dl > dh).sum())} of {n}')
add('shrinkage_slope_through_half', slope(L, H), boot(lambda i: slope(L[i], H[i])))
loo = np.array([abs(.5 + slope(np.delete(L, i), np.delete(H, i)) * (L[i] - .5) - H[i]) for i in range(n)])
add('mae_llm_shrunk_leave_one_out', loo.mean(), boot(lambda i: loo[i].mean()), note='slope refitted without the evaluated scenario')
add('mae_shrunk_minus_raw', (loo - err).mean(), boot(lambda i: (loo - err)[i].mean()))
e = stats.pearsonr(S, err); eci = e.confidence_interval()
add('pearson_surs_abs_error', e.statistic, boot(lambda i: pear(S[i], err[i])), e.pvalue, f'Fisher 95% CI [{eci.low:.4f}, {eci.high:.4f}]')
es = stats.spearmanr(S, err); add('spearman_surs_abs_error', es.statistic, boot(lambda i: stats.spearmanr(S[i], err[i])[0]), es.pvalue)
pd.DataFrame(rows).to_csv(OUT / 'direct_alignment.csv', index=False, lineterminator='\n')

# By model and persona depth (balanced runs 1-2, base scenarios).
c = calls[calls.run_number.isin([1, 2]) & calls.test_id.isin(h.test_id)].copy(); c['y'] = c.parsed_choice.eq('A').astype(float)
Hs = pd.Series(H, index=h.test_id); out = []; errs = {}
for col in ['model', 'persona_type']:
    for g, q in c.groupby(col):
        p = q.groupby('test_id').y.mean().reindex(Hs.index)
        errs[g] = (p - Hs).abs().to_numpy(); band = boot(lambda i: errs[g][i].mean())
        out.append(dict(factor=col, level=g, n_calls=len(q), same_majority=int(((p > .5) == (Hs > .5)).sum()), ties=int((p == .5).sum()),
                        mae=errs[g].mean(), mae_scenario_band_low=band[0], mae_scenario_band_high=band[1], pearson_r=pear(p, Hs), mean_decisiveness=(2 * p - 1).abs().mean()))
out.append(dict(factor='pooled', level='all', n_calls=len(c), same_majority=int(((L > .5) == (H > .5)).sum()), ties=0, mae=err.mean(), pearson_r=r.statistic, mean_decisiveness=dl.mean()))
pd.DataFrame(out).to_csv(OUT / 'alignment_by_model_depth.csv', index=False, lineterminator='\n')
con = []
for a, b_ in [('biographical', 'demographic'), ('interview', 'demographic'), ('interview', 'biographical')]:
    d = errs[a] - errs[b_]; band = boot(lambda i: d[i].mean())
    con.append(dict(contrast=f'{a}_minus_{b_}', mae_difference=d.mean(), scenario_band_low=band[0], scenario_band_high=band[1], scenarios_with_lower_error=int((d < 0).sum())))
pd.DataFrame(con).to_csv(OUT / 'depth_error_contrasts.csv', index=False, lineterminator='\n')

# Exact bounds when ANY one of the 80 participants is removed: all 2^23 response vectors are enumerated.
p0, p1 = k / (N_PEOPLE - 1), (k - 1) / (N_PEOPLE - 1)   # removed person chose B / chose A
bits = lambda m: ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).astype(bool)
def corr_bounds(x, y0, y1):
    z = (x - x.mean()) / np.sqrt(((x - x.mean()) ** 2).sum())
    a = np.where(bits(12), y1[:12], y0[:12]); b = np.where(bits(n - 12), y1[12:], y0[12:])
    A = a @ z[:12], a.sum(1), (a ** 2).sum(1); lo, hi = 9., -9.
    for t in b:
        v = (A[0] + t @ z[12:]) / np.sqrt(A[2] + t @ t - (A[1] + t.sum()) ** 2 / n); lo, hi = min(lo, v.min()), max(hi, v.max())
    return lo, hi
pval = lambda r_: 2 * stats.t.sf(abs(r_) * np.sqrt((n - 2) / (1 - r_ * r_)), n - 2)
s0, s1 = (L > .5) == (p0 > .5), (L > .5) == (p1 > .5); e0, e1 = np.abs(L - p0), np.abs(L - p1); cp = h.domain.eq('COPY').to_numpy()
b = []
def bound(name, full, lo, hi, p=False): b.append(dict(statistic=name, all_80=full, min_after_removing_one=lo, max_after_removing_one=hi, p_at_min=pval(lo) if p else np.nan, p_at_max=pval(hi) if p else np.nan))
bound('pearson_surs_human_decisiveness', pear(S, dh), *corr_bounds(S, np.abs(2 * p0 - 1), np.abs(2 * p1 - 1)), p=True)
bound('pearson_llm_human_rate', r.statistic, *corr_bounds(L, p0, p1), p=True)
bound('pearson_surs_abs_error', e.statistic, *corr_bounds(S, e0, e1), p=True)
bound('same_majority_count', int(((L > .5) == (H > .5)).sum()), int(np.minimum(s0, s1).sum()), int(np.maximum(s0, s1).sum()))
bound('mae_llm', err.mean(), np.minimum(e0, e1).mean(), np.maximum(e0, e1).mean())
bound('copy_mean_human_rate', H[cp].mean(), p1[cp].mean(), p0[cp].mean())
pd.DataFrame(b).to_csv(OUT / 'participant_removal_bounds.csv', index=False, lineterminator='\n')
