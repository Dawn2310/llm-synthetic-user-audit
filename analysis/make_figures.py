"""Draw Figures 2-7, S1 and S2 from the tables in results/ (no API calls).
Figure 1 is a diagram: see figures/Figure_1_design.drawio.
Run from the repository root:  python analysis/make_figures.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]; RES, FIG = ROOT / 'results', ROOT / 'figures'
rd = lambda f: pd.read_csv(RES / f)
INK, MUTED, GRID = '#191919', '#666666', '#D9D9D9'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#8A8A8A', 'xtick.color': INK, 'ytick.color': INK, 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'          # colour-vision-checked triple; shapes repeat the coding
DOMAIN = {'UI': (BLUE, 'o', 'UI/UX'), 'COPY': (ORANGE, 's', 'Copy/Messaging'), 'REC': (GREEN, '^', 'Recommendation')}
TIER = {'High': ('#0f3d73', 's'), 'Moderate': ('#5b95d8', 'o'), 'Low': ('#A9C6EA', 'v')}   # ordered: one hue
MODEL = {'gpt-4o': 'GPT-4o', 'claude-3.5-sonnet': 'Claude\nSonnet 4.6', 'llama-3.3-70b': 'Llama 3.3\n70B', 'deepseek-v4-flash': 'DeepSeek-\nV4-Flash'}
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f'{name}.pdf'); fig.savefig(FIG / f'{name}.png', dpi=300); plt.close(fig)
human, order = rd('human_scenario_alignment.csv'), rd('order_contrasts.csv')

# Figure 2: description versions
pr = rd('prompt_rates.csv'); fam = ['COPY-04', 'REC-03', 'REC-06', 'UI-01', 'UI-09']
fig, ax = plt.subplots(figsize=(7.4, 3.5))
for j, (v, c, m, lab) in enumerate([('V1', BLUE, 'o', 'V1 original'), ('V2', ORANGE, 's', 'V2 concise'), ('V3', GREEN, '^', 'V3 expanded')]):
    z = pr[pr.version.eq(v)].set_index('family').loc[fam]; y = z.P_A_primary * 100
    ax.errorbar(np.arange(5) + (j - 1) * .22, y, yerr=[y - z.conditional95_low * 100, z.conditional95_high * 100 - y], fmt=m, color=c, label=lab, capsize=3, ms=6.5)
ax.axhline(50, color=MUTED, ls=':', lw=.9); ax.set(xticks=range(5), xticklabels=fam, ylabel='Selection of design A (%)', ylim=(-3, 103))
ax.legend(ncol=3, frameon=False, loc='upper left', bbox_to_anchor=(0, 1.16)); save(fig, 'Figure_2_description')

# Figure 3: order gaps
o = order.sort_values('original_minus_swapped').reset_index(drop=True); dom = o.test_id.str.split('-').str[0]
fig, ax = plt.subplots(figsize=(7.4, 6.2)); ax.axvline(0, color=MUTED, lw=.9)
for d, (c, m, lab) in DOMAIN.items():
    z = o[dom.eq(d)]; x = z.original_minus_swapped * 100
    ax.errorbar(x, z.index, xerr=[x - z.conditional95_low * 100, z.conditional95_high * 100 - x], fmt=m, color=c, ms=5, capsize=2, lw=1, label=lab)
ax.set(yticks=o.index, yticklabels=o.test_id, xlabel='Selection of design A: original minus swapped order (percentage points)', ylim=(-.8, 32.8)); ax.tick_params(axis='y', labelsize=7.5)
ax.legend(frameon=False, loc='lower right', fontsize=8.5); save(fig, 'Figure_3_order')

# Figure 4: consensus and error by depth
lev = ['demographic', 'biographical', 'interview']; dc = rd('depth_consensus.csv').set_index('depth').loc[lev]
al = rd('alignment_by_model_depth.csv').set_index('level').loc[lev]; x = np.arange(3); lab = ['Demographic\n(7 words)', 'Biographical\n(63 words)', 'Interview\n(124 words)']
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
for a, y, lo, hi, t, yl, top in [(ax[0], dc.full_consensus, dc.profile_band95_low, dc.profile_band95_high, '(a) All four models agree', 'Four-model consensus (%)', 100),
                                 (ax[1], al.mae, al.mae_scenario_band_low, al.mae_scenario_band_high, '(b) Distance from human choices', 'Mean absolute error (percentage points)', 33)]:
    y, lo, hi = y * 100, lo * 100, hi * 100
    a.bar(x, y, width=.55, color=BLUE); a.errorbar(x, y, yerr=[y - lo, hi - y], fmt='none', ecolor=INK, capsize=4, lw=1)
    for i in x: a.text(i, hi.iloc[i] + top * .015, f'{y.iloc[i]:.1f}', ha='center', va='bottom')
    a.set(xticks=x, xticklabels=lab, ylabel=yl, title=t, ylim=(0, top))
save(fig, 'Figure_4_depth')

# Figure 5: LLM vs human
fig, a = plt.subplots(figsize=(5.4, 5.0)); L, H = human.P_A_primary * 100, human.human_A_rate * 100
for c in ((0, 0), (50, 50)): a.add_patch(plt.Rectangle(c, 50, 50, color='#F1F1F1', zorder=0))
a.plot([0, 100], [0, 100], color=MUTED, lw=.9, ls=':'); a.text(93, 96.5, 'equal', fontsize=7.8, color=MUTED, ha='right')
for d, (c, m, lab_) in DOMAIN.items():
    q = human.domain.eq(d); a.scatter(H[q], L[q], color=c, marker=m, s=48, edgecolor='white', lw=.8, label=lab_, zorder=3)
off = {'UI-01': (-6, 7, 'right'), 'REC-07': (-6, 6, 'right'), 'COPY-11': (7, -4, 'left'), 'COPY-09': (7, -3, 'left'), 'UI-09': (7, -3, 'left')}
for _, r in human[human.test_id.isin(off)].iterrows():
    dx, dy, ha = off[r.test_id]; a.annotate(r.test_id, (r.human_A_rate * 100, r.P_A_primary * 100), xytext=(dx, dy), textcoords='offset points', fontsize=8, ha=ha)
a.set(xlim=(0, 102), ylim=(0, 102), xlabel='Human selection of design A (%)', ylabel='LLM selection of design A (%)'); a.set_aspect('equal'); a.legend(frameon=False, fontsize=8.5, ncol=3, loc='lower center', bbox_to_anchor=(.48, 1.0), columnspacing=1, handletextpad=.3)
save(fig, 'Figure_5_llm_human')

# Figure 6: SURS against human decisiveness and absolute error
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.8))
for a, col, k, yl, t in [(ax[0], 'human_consensus', 1, 'Human decisiveness', '(a) SURS and human decisiveness'), (ax[1], 'abs_error_primary', 100, 'Absolute LLM–human difference (pp)', '(b) SURS and distance from humans')]:
    for f, (c, m) in TIER.items():
        z = human[human.flag.eq(f)]; a.scatter(z.SURS, z[col] * k, color=c, marker=m, s=46, edgecolor=INK, lw=.5, label=f'{f} (n = {len(z)})', zorder=3)
    for v in (.6, .8): a.axvline(v, color=GRID, lw=1, zorder=0)
    a.set(xlabel='SURS', ylabel=yl, title=t, xlim=(.53, .96)); a.set_ylim(0, a.get_ylim()[1] * 1.06)
for i, col, k, lst in [(0, 'human_consensus', 1, {'COPY-09': (6, 3), 'COPY-05': (-42, -13), 'UI-07': (-34, 3)}), (1, 'abs_error_primary', 100, {'COPY-09': (6, -10), 'UI-09': (6, 2), 'UI-07': (6, 0)})]:
    for t, xy in lst.items():
        r = human[human.test_id.eq(t)].iloc[0]; ax[i].annotate(t, (r.SURS, r[col] * k), xytext=xy, textcoords='offset points', fontsize=8)
hd, lb = ax[0].get_legend_handles_labels(); fig.tight_layout(); fig.legend(hd, lb, frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(.5, 1.0), fontsize=8.5)
for e in ('pdf', 'png'): fig.savefig(FIG / f'Figure_6_surs_human.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)

# Figure 7: Copy/Messaging
z = human[human.domain.eq('COPY')].sort_values('test_id'); y = np.arange(len(z)); fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.axvline(50, color=MUTED, ls=':', lw=.9)
ax.hlines(y, z.P_A_primary * 100, z.human_A_rate * 100, color='#BDBDBD', lw=2); ax.scatter(z.P_A_primary * 100, y, color=BLUE, s=48, label='LLM', zorder=3); ax.scatter(z.human_A_rate * 100, y, color=ORANGE, marker='s', s=44, label='Human', zorder=3)
ax.set(yticks=y, yticklabels=z.test_id, xlabel='Selection of design A (%)', xlim=(0, 100)); ax.invert_yaxis(); ax.legend(frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0)); save(fig, 'Figure_7_copy')

# Figure S1: pairwise model agreement
calls = pd.read_csv(ROOT / 'data' / 'llm_calls.csv')
p = calls[calls.run_number.isin([1, 2]) & calls.test_id.isin(human.test_id)].copy(); p['y'] = p.parsed_choice.eq('A').astype(int)
w = p.pivot_table(index=['test_id', 'persona_id', 'run_number'], columns='model', values='y', aggfunc='first').dropna(); ms = list(MODEL); rows = []
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7)); A, K = np.full((4, 4), np.nan), np.full((4, 4), np.nan)
for i, a in enumerate(ms):
    for j, b in enumerate(ms):
        if i == j: continue
        po = (w[a] == w[b]).mean(); pa, pb = w[a].mean(), w[b].mean(); pe = pa * pb + (1 - pa) * (1 - pb); A[i, j], K[i, j] = po * 100, (po - pe) / (1 - pe)
        if i < j: rows.append(dict(model_a=a, model_b=b, n_matched=len(w), agreement_pct=A[i, j], cohen_kappa=K[i, j]))
pd.DataFrame(rows).to_csv(RES / 'model_pairwise_agreement.csv', index=False, lineterminator='\n')
for ax, M, t, f, lo, hi in [(axes[0], A, '(a) Raw agreement (%)', '{:.1f}', 50, 100), (axes[1], K, "(b) Cohen's κ", '{:.2f}', 0, 1)]:
    ax.pcolormesh(np.arange(5) - .5, np.arange(5) - .5, np.ma.masked_invalid(M), cmap='Blues', vmin=lo, vmax=hi, edgecolors='white', linewidth=1.5); ax.set(xlim=(-.5, 3.5), ylim=(3.5, -.5), title=t); ax.set_aspect('equal')
    for i in range(4):
        for j in range(4):
            if i != j: ax.text(j, i, f.format(M[i, j]), ha='center', va='center', color='white' if (M[i, j] - lo) / (hi - lo) > .55 else INK)
    ax.set_xticks(range(4), MODEL.values(), fontsize=7.5); ax.set_yticks(range(4), MODEL.values(), fontsize=7.5); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
save(fig, 'Figure_S1_model_agreement')

# Figure S2: SURS for all IDs
s = rd('surs_full_precision.csv').sort_values('SURS'); y = np.arange(len(s)); fig, ax = plt.subplots(figsize=(7.4, 6.2)); ax.barh(y, s.SURS, color=[TIER[f][0] for f in s.flag], height=.7)
for v in (.6, .8): ax.axvline(v, color=INK, ls='--', lw=.8); ax.text(v, len(s) - .2, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
ax.set(yticks=y, yticklabels=s.test_id, xlim=(0, 1), ylim=(-.8, len(s) + .6), xlabel='SURS'); ax.tick_params(axis='y', labelsize=7.5)
ax.legend(handles=[Patch(color=TIER[t][0], label=f'{t} (n = {int(s.flag.eq(t).sum())})') for t in TIER], frameon=True, edgecolor='none', loc='lower right', fontsize=8.5); save(fig, 'Figure_S2_surs')
print('figures written')
