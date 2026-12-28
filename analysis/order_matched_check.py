"""Compare human rates with LLM rates from the option order that survey participants saw.
Run from the repository root:  python analysis/order_matched_check.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'results'
placement = pd.read_csv(ROOT / 'survey' / 'option_placement.csv').set_index('test_id'); assert len(placement) == 23
h = pd.read_csv(OUT / 'human_scenario_alignment.csv').set_index('test_id')
o = pd.read_csv(OUT / 'order_contrasts.csv').set_index('test_id').loc[h.index]
first = placement.first_option.loc[h.index]
L = np.where(first.eq('A'), o.P_A_original, o.P_A_swapped); H = h.human_A_rate.to_numpy(); r = stats.pearsonr(L, H); s = stats.pearsonr(h.SURS, abs(L - H))
out = dict(scenarios_with_A_first=int(first.eq('A').sum()), human_mean_first_option_rate=float(np.where(first.eq('A'), H, 1 - H).mean()),
           llm_mean_first_option_rate_same_order=float(np.where(first.eq('A'), L, 1 - L).mean()), pearson_r=float(r.statistic), pearson_p=float(r.pvalue),
           same_majority=int(((L > .5) == (H > .5)).sum()), llm_ties=int((L == .5).sum()), mae=float(abs(L - H).mean()), llm_decisiveness=float(abs(2 * L - 1).mean()),
           pearson_surs_abs_error=float(s.statistic), pearson_surs_abs_error_p=float(s.pvalue))
with open(OUT / 'order_matched_check.json', 'w', newline='\n') as f: f.write(json.dumps(out, indent=2) + '\n')
print(json.dumps(out, indent=2))
print([t for t, a, b in zip(h.index, L, H) if (a > .5) != (b > .5)])
