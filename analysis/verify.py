"""Recompute every result and compare it with the released tables.

Runs the analysis scripts in a temporary copy of the repository, so released files are never changed.
Run from the repository root:  python analysis/verify.py
"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGES = [['main_analysis.py'], ['human_comparison.py', 'order_matched_check.py', 'surs_common_components.py'], ['make_figures.py']]  # scripts in one stage run in parallel
INPUTS = ['data', 'scenarios', 'personas', 'survey', 'collection', 'analysis']


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    return bool(np.isclose(a, b, rtol=1e-6, atol=1e-9)) if isinstance(a, (int, float)) else a == b


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    for name in INPUTS:
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns('__pycache__', '*.db'))
    (work / 'results').mkdir()
    (work / 'figures').mkdir()
    for stage in STAGES:
        print('running', ', '.join(stage), '...', flush=True)
        jobs = [(s, subprocess.Popen([sys.executable, '-X', 'utf8', str(work / 'analysis' / s)], stdout=subprocess.DEVNULL)) for s in stage]
        failed = [s for s, job in jobs if job.wait() != 0]
        assert not failed, f'failed: {failed}'
    released = {p.name for p in (ROOT / 'results').iterdir() if p.suffix in ('.csv', '.json')}
    recomputed = {p.name for p in (work / 'results').iterdir()}
    assert released == recomputed, f'different file sets: {sorted(released ^ recomputed)}'
    for name in sorted(released):
        old, new = ROOT / 'results' / name, work / 'results' / name
        if name.endswith('.json'):
            assert close(json.loads(old.read_text(encoding='utf-8')), json.loads(new.read_text(encoding='utf-8'))), name
        else:
            pd.testing.assert_frame_equal(pd.read_csv(old), pd.read_csv(new), rtol=1e-6, atol=1e-9, obj=name)

# Headline numbers, computed directly from the call-level data.
calls = pd.read_csv(ROOT / 'data' / 'llm_calls.csv')
human = pd.read_csv(ROOT / 'data' / 'human_selection_rates.csv').set_index('test_id').human_A_rate
llm = calls[calls.run_number.isin([1, 2])].assign(y=lambda x: x.parsed_choice.eq('A')).groupby('test_id').y.mean().loc[human.index]
same = int(((llm > .5) == (human > .5)).sum())
r, mae, half = np.corrcoef(llm, human)[0, 1], (llm - human).abs().mean() * 100, (human - .5).abs().mean() * 100
assert (len(calls), same, round(r, 2), round(mae, 1), round(half, 1)) == (32028, 19, .79, 14.1, 16.2)
print(f'PASS: {len(released)} result files reproduced')
print(f'      same majority {same}/23, r = {r:.2f}, MAE = {mae:.1f} points (always predicting 50%: {half:.1f})')
