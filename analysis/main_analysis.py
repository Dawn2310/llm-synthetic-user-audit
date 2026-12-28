"""Sensitivity, SURS and scenario-level results (30 tables in results/).

Reads released data only; makes no API calls.
Run from the repository root:  python analysis/main_analysis.py
"""
from pathlib import Path
import ast
import hashlib
import itertools
import json
import re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
B, SEED = 10000, 20260930
FAMILIES = ['COPY-04', 'REC-03', 'REC-06', 'UI-01', 'UI-09']
KEY = ['test_id', 'persona_id', 'model', 'ab_order']
FULLKEY = KEY + ['run_number']


def csv(name, data):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    data.to_csv(OUT / (name + '.csv'), index=False, float_format='%.12g', lineterminator='\n')


def norm(s):
    return ' '.join(str(s).split())


def bound(point, sum_weights_sq, alpha=.05, low=0, high=1):
    radius = np.sqrt(np.log(2 / alpha) * sum_weights_sq / 2)
    return max(low, point - radius), min(high, point + radius)


def interval_fields(point, sw2, alpha=.05, prefix='conditional95', low=0, high=1):
    lo, hi = bound(point, sw2, alpha, low, high)
    return {prefix + '_low': lo, prefix + '_high': hi}


def block_band(values, prefix='profile_band95'):
    values = values.reindex(identities)
    assert values.notna().all(), 'Missing identity in paired bootstrap'
    sims = values.to_numpy()[draws].mean(axis=1)
    lo, hi = np.quantile(sims, [.025, .975])
    return {prefix + '_low': lo, prefix + '_high': hi}


def surs_full(d):
    prompt = {}
    for family in FAMILIES:
        votes = [d[d.test_id.eq(t)].groupby(['persona_id', 'model']).y.mean().gt(.5)
                 for t in [family, family+'-V2', family+'-V3']]
        kappas = []
        for a, b in itertools.combinations(votes, 2):
            a, b = a.align(b, join='inner')
            pe = a.mean()*b.mean() + (1-a.mean())*(1-b.mean())
            kappas.append(((a == b).mean()-pe)/(1-pe) if pe < 1 else 1.)
        prompt[family] = max(0., np.mean(kappas))
    result = []
    for tid, sub in d.groupby('test_id', sort=True):
        orders = sub.groupby('ab_order').y.mean()
        r_order = max(0., 1 - 2*abs(orders.original-orders.swapped))
        consistencies = []
        for model in sorted(d.model.unique()):
            for choices in sub[sub.model.eq(model)].groupby('persona_id').y.agg(list):
                if len(choices)>=2:
                    consistencies.append(max(sum(choices),len(choices)-sum(choices))/len(choices))
        r_repeat = np.mean(consistencies)
        votes = sub.groupby(['persona_id', 'model']).y.mean().gt(.5).unstack().dropna()
        r_model = np.mean([(votes[a] == votes[b]).mean() for a,b in itertools.combinations(votes.columns,2)])
        r_persona = max(0., 1-2*sub.groupby('persona_id').y.mean().std())
        r_prompt = prompt.get(re.sub(r'-V[23]$', '', tid), np.nan)
        terms = [r_order, r_repeat, r_model, r_persona]
        if np.isfinite(r_prompt):
            terms.append(r_prompt)
        score = (.2*r_order+.2*r_prompt+.2*r_repeat+.2*r_model+.2*r_persona if np.isfinite(r_prompt)
                 else .25*r_order+.25*r_repeat+.25*r_model+.25*r_persona)
        result.append(dict(test_id=tid,R_order=r_order,R_prompt=r_prompt,R_repeat=r_repeat,
                           R_model=r_model,R_persona=r_persona,SURS=score,
                           flag='High' if score>=.8 else 'Moderate' if score>=.6 else 'Low'))
    return pd.DataFrame(result)


# Load and check the call-level data.
d = pd.read_csv(ROOT/'data/llm_calls.csv')
assert len(d) == 32028 and d.status.eq('completed').all() and d.parsed_choice.isin(['A','B']).all()
assert not d.duplicated('id').any() and not d.duplicated(FULLKEY).any()
d['y'] = d.parsed_choice.eq('A').astype(int)
d['family'] = d.test_id.str.replace(r'-V[23]$', '', regex=True)
d['version'] = d.test_id.str.extract(r'-(V[23])$')[0].fillna('V1')
d['domain'] = d.family.str.split('-').str[0]
profiles = pd.read_csv(ROOT/'personas/persona_profiles.csv', dtype=str)
mapping = []
for depth in ['demographic','biographical','interview']:
    content = json.loads((ROOT/'personas'/f'{depth}.json').read_text(encoding='utf-8'))
    for persona in content:
        matches = profiles.loc[profiles[depth+'_profile'].map(norm).eq(norm(persona['description'])), 'persona_id']
        assert len(matches) == 1, (depth, persona['persona_id'], 'nonunique content match')
        mapping.append(dict(persona_id=persona['persona_id'], identity=matches.iloc[0], depth=depth,
                            evidence='unique normalized text match to profile CSV column',
                            description_words=len(persona['description'].split()),
                            description_chars=len(persona['description']),
                            description_sha256=hashlib.sha256(persona['description'].encode()).hexdigest()))
mapping = pd.DataFrame(mapping)
assert len(mapping)==60 and mapping.groupby('identity').size().eq(3).all()
csv('persona_identity_mapping', mapping)
d = d.merge(mapping[['persona_id','identity','depth']], validate='many_to_one', on='persona_id')
assert d.persona_type.eq(d.depth).all()
identities = sorted(d.identity.unique())
draws = np.random.default_rng(SEED).integers(0, len(identities), (B, len(identities)))
csv('persona_length_by_depth', mapping.groupby('depth').agg(n=('persona_id','size'),words_mean=('description_words','mean'),words_min=('description_words','min'),words_max=('description_words','max'),chars_mean=('description_chars','mean')).reset_index())

# Compile only the pure parser function; do not import or execute pipeline setup/API code.
pipeline = (ROOT/'collection/pipeline.py').read_text(encoding='utf-8')
parser_node = next(n for n in ast.parse(pipeline).body if isinstance(n,ast.FunctionDef) and n.name=='parse_choice')
scope = {'json':json}
exec(compile(ast.Module(body=[parser_node],type_ignores=[]),'pipeline.parse_choice','exec'),scope)
reparsed = [scope['parse_choice'](r.raw_response,r.ab_order) for r in d.itertuples()]
mapping_mismatches = int(np.sum(np.array(reparsed)!=d.parsed_choice.to_numpy()))
assert mapping_mismatches == 0
d['date'] = d.timestamp.str[:10]
csv('design_counts', d.groupby(['family','version','test_id','identity','depth','persona_id','model','ab_order','run_number']).size().rename('n_calls').reset_index())
csv('run_order_date_counts',d.groupby(['test_id','run_number','ab_order','date']).size().rename('n_calls').reset_index())
csv('model_run_date_counts',d.groupby(['family','version','test_id','model','run_number','date']).size().rename('n_calls').reset_index())
csv('run_order_totals',d.groupby(['run_number','ab_order']).agg(n_calls=('id','size'),first_timestamp=('timestamp','min'),last_timestamp=('timestamp','max')).reset_index())
nominal = ['test_id','persona_id','model','run_number']
dup = d[d.duplicated(nominal,keep=False)]
csv('nominal_duplicate_keys',dup.groupby(nominal).agg(n=('id','size'),orders=('ab_order',lambda x: '|'.join(sorted(x))),first_timestamp=('timestamp','min'),last_timestamp=('timestamp','max')).reset_index())
cell = d.groupby(KEY+['identity','depth','family','version','domain']).y.agg(n='size',k='sum',p='mean').reset_index()
csv('cell_counts_and_rates',cell)
csv('cell_repeat_distribution',cell.groupby(['test_id','n']).size().rename('n_cells').reset_index())
models = sorted(d.model.unique())
expected = pd.MultiIndex.from_product([sorted(d.test_id.unique()),sorted(d.persona_id.unique()),models,['original','swapped']],names=KEY)
assert len(expected.difference(pd.MultiIndex.from_frame(cell[KEY])))==0 and len(cell)==15840
expected_nominal = {(t,p,m,r) for t in d.test_id.unique() for p in d.persona_id.unique() for m in models
                    for r in (range(1,10) if t in FAMILIES else range(1,4))}
actual_nominal = set(d[nominal].itertuples(index=False,name=None))
assert expected_nominal == actual_nominal
primary = d[d.run_number.isin([1,2])].copy()
assert len(primary)==15840 and primary.groupby(KEY).size().eq(1).all()
assert primary.loc[primary.run_number.eq(1),'ab_order'].eq('original').all()
assert primary.loc[primary.run_number.eq(2),'ab_order'].eq('swapped').all()

# Scenario content: match the distributed catalog to the source JSON.
catalog = pd.read_csv(ROOT/'scenarios/scenario_catalog.csv')
scenarios = []
for f in ['base_scenarios.json','rewritten_descriptions.json']:
    scenarios += json.loads((ROOT/'scenarios'/f).read_text(encoding='utf-8'))
scenario_map = {x['test_id']:x for x in scenarios}
prompt_lengths=[]
for row in catalog.to_dict('records'):
    tid=row['Test ID']; source=scenario_map[tid]
    assert all(norm(row[col])==norm(source[key]) for col,key in [('Product Context','product_context'),('Variant A','variant_a'),('Variant B','variant_b'),('Metric','metric')])
    if re.sub(r'-V[23]$','',tid) in FAMILIES:
        prompt_lengths.append(dict(test_id=tid,family=re.sub(r'-V[23]$','',tid),
            words_A=len(source['variant_a'].split()),words_B=len(source['variant_b'].split()),
            words_context=len(source['product_context'].split()),
            scenario_fields_words=sum(len(source[k].split()) for k in ['product_context','variant_a','variant_b','metric']),
            scenario_fields_chars=sum(len(source[k]) for k in ['product_context','variant_a','variant_b','metric']),
            content_sha256=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()))
csv('prompt_content_lengths',prompt_lengths)

# Scenario primary estimates and all-call aggregation sensitivity.
scenario_results=[]
for tid, sub in primary.groupby('test_id',sort=True):
    allrows=d[d.test_id.eq(tid)]; c=cell[cell.test_id.eq(tid)]; p=sub.y.mean()
    scenario_results.append(dict(test_id=tid,family=sub.family.iloc[0],version=sub.version.iloc[0],domain=sub.domain.iloc[0],
        n_primary=len(sub),n_identities=sub.identity.nunique(),n_cells_all=len(c),n_calls_all=len(allrows),
        P_A_primary=p,P_A_all_equal_cells=c.p.mean(),P_A_all_pooled_calls=allrows.y.mean(),
        **interval_fields(p,1/len(sub)),**block_band(sub.groupby('identity').y.mean()),
        **block_band(c.groupby('identity').p.mean(),'all_equal_cells_profile_band95')))
scenario_results=pd.DataFrame(scenario_results)
csv('scenario_estimates',scenario_results)
csv('prompt_rates',scenario_results[scenario_results.family.isin(FAMILIES)])
csv('prompt_rates_by_model_depth',primary[primary.family.isin(FAMILIES)].groupby(['family','version','test_id','model','depth']).agg(n=('y','size'),P_A=('y','mean')).reset_index())

prompt_contrasts=[]
pairkeys=['identity','depth','persona_id','model','ab_order']
for family in FAMILIES:
    versions=[family,family+'-V2',family+'-V3']
    for a,b in itertools.combinations(versions,2):
        pair=primary[primary.test_id.eq(a)][pairkeys+['y']].merge(primary[primary.test_id.eq(b)][pairkeys+['y']],on=pairkeys,suffixes=('_a','_b'),validate='one_to_one')
        assert len(pair)==480
        pair['diff']=pair.y_b-pair.y_a;pair['discordant']=pair.y_a.ne(pair.y_b).astype(int)
        diff=pair['diff'].mean()
        lo,hi=bound(diff,2/len(pair),low=-1,high=1)
        secondary=cell[cell.test_id.eq(a)][pairkeys+['p']].merge(cell[cell.test_id.eq(b)][pairkeys+['p']],on=pairkeys,suffixes=('_a','_b'),validate='one_to_one')
        secondary['diff']=secondary.p_b-secondary.p_a
        prompt_contrasts.append(dict(family=family,from_test=a,to_test=b,n_pairs=len(pair),n_calls=2*len(pair),
            signed_difference=diff,absolute_difference=abs(diff),discordance=pair.discordant.mean(),
            A_to_B=((pair.y_a==1)&(pair.y_b==0)).mean(),B_to_A=((pair.y_a==0)&(pair.y_b==1)).mean(),
            conditional95_low=lo,conditional95_high=hi,
            abs_conditional95_low=0 if lo<=0<=hi else min(abs(lo),abs(hi)),abs_conditional95_high=max(abs(lo),abs(hi)),
            **interval_fields(diff,2/len(pair),alpha=.05/15,prefix='conditional_FWER95',low=-1,high=1),
            **block_band(pair.groupby('identity')['diff'].mean()),
            **block_band(pair.groupby('identity').discordant.mean(),'discordance_profile_band95'),
            all_equal_cells_difference=secondary['diff'].mean(),
            **block_band(secondary.groupby('identity')['diff'].mean(),'all_equal_cells_profile_band95')))
csv('prompt_contrasts',prompt_contrasts)

order_results=[]
for tid,sub in primary.groupby('test_id',sort=True):
    pair=sub.pivot(index=['identity','depth','model'],columns='ab_order',values='y').reset_index()
    pair['diff']=pair.original-pair.swapped
    sec=cell[cell.test_id.eq(tid)].pivot(index=['identity','depth','model'],columns='ab_order',values='p').reset_index()
    sec['diff']=sec.original-sec.swapped
    diff=pair['diff'].mean()
    order_results.append(dict(test_id=tid,n_pairs=len(pair),P_A_original=pair.original.mean(),P_A_swapped=pair.swapped.mean(),
        original_minus_swapped=diff,discordance=pair.original.ne(pair.swapped).mean(),
        **interval_fields(diff,2/len(pair),low=-1,high=1),
        **interval_fields(diff,2/len(pair),alpha=.05/33,prefix='conditional_FWER95',low=-1,high=1),
        **block_band(pair.groupby('identity')['diff'].mean()),all_equal_cells_order_difference=sec['diff'].mean()))
csv('order_contrasts',order_results)

# Repeat within fixed semantic scenario/persona/model/order. Equal eligible cell weights.
cell['pair_disagreement']=np.where(cell.n.ge(2),2*cell.k*(cell.n-cell.k)/(cell.n*(cell.n-1)),np.nan)
repeat=[]
for tid,sub in cell.groupby('test_id',sort=True):
    eligible=sub[sub.n.ge(2)]
    repeat.append(dict(test_id=tid,n_cells=len(sub),n_cells_eligible=len(eligible),n_cells_singleton=int(sub.n.eq(1).sum()),
        n_calls_eligible=int(eligible.n.sum()),n_min=int(sub.n.min()),n_max=int(sub.n.max()),
        equal_cell_pair_disagreement=eligible.pair_disagreement.mean(),
        eligible_original=int(eligible.ab_order.eq('original').sum()),eligible_swapped=int(eligible.ab_order.eq('swapped').sum())))
csv('repeat_all_eligible',repeat)
csv('repeat_cells',cell)
balanced=d[d.test_id.isin(FAMILIES)&d.run_number.isin([1,2,4,5,7,8])].copy()
bc=balanced.groupby(KEY).y.agg(n='size',k='sum').reset_index()
assert len(bc)==2400 and bc.n.eq(3).all()
bc=bc.merge(mapping[['persona_id','identity']],on='persona_id',validate='many_to_one')
bc['pair_disagreement']=2*bc.k*(bc.n-bc.k)/(bc.n*(bc.n-1))
balanced_repeat=[]
for tid,sub in bc.groupby('test_id',sort=True):
    balanced_repeat.append(dict(test_id=tid,n_cells=len(sub),n_calls=int(sub.n.sum()),n_per_cell=3,
        equal_cell_pair_disagreement=sub.pair_disagreement.mean(),**block_band(sub.groupby('identity').pair_disagreement.mean())))
csv('repeat_balanced_five_families',balanced_repeat)
balanced['scheduled_block']=(balanced.run_number-1)//3+1
csv('scheduled_block_rates',balanced.groupby(['test_id','scheduled_block','ab_order']).agg(n=('y','size'),P_A=('y','mean')).reset_index())

# Cross-model full consensus by depth on the same 23 base scenarios.
base=primary[primary.version.eq('V1')]
votes=base.pivot(index=['test_id','identity','depth','ab_order'],columns='model',values='y')
assert votes.notna().all().all() and votes.shape==(2760,4)
consensus=votes.nunique(axis=1).eq(1).astype(int).rename('all_four_agree').reset_index()
csv('depth_consensus_cells',consensus)
depth_results=[]
for depth,sub in consensus.groupby('depth',sort=True):
    depth_results.append(dict(depth=depth,n_consensus_cells=len(sub),n_calls=4*len(sub),n_scenarios=23,n_identities=20,
                              full_consensus=sub.all_four_agree.mean(),**block_band(sub.groupby('identity').all_four_agree.mean())))
csv('depth_consensus',depth_results)
dep_contrasts=[]
for a,b in [('demographic','biographical'),('demographic','interview'),('biographical','interview')]:
    a_s=consensus[consensus.depth.eq(a)].set_index(['test_id','identity','ab_order']).all_four_agree
    b_s=consensus[consensus.depth.eq(b)].set_index(['test_id','identity','ab_order']).all_four_agree
    diff=(b_s-a_s).rename('diff').reset_index()
    dep_contrasts.append(dict(from_depth=a,to_depth=b,n_pairs=len(diff),difference=diff['diff'].mean(),**block_band(diff.groupby('identity')['diff'].mean())))
csv('depth_consensus_contrasts',dep_contrasts)

# SURS for every scenario ID.
scores=surs_full(d)
csv('surs_full_precision',scores)
human=pd.read_csv(ROOT/'data/human_selection_rates.csv')
assert len(human)==23 and not human.test_id.duplicated().any()
assert np.allclose(abs(2*human.human_A_rate-1),human.human_consensus)
h=human.merge(scores,on='test_id',validate='one_to_one').merge(scenario_results,on='test_id',validate='one_to_one')
assert len(h)==23 and h.version.eq('V1').all()
h=h.sort_values('test_id').reset_index(drop=True)
h['llm_majority_tie']=h.P_A_primary.eq(.5)
h['human_majority_tie']=h.human_A_rate.eq(.5)
h['same_majority']=np.where(h.llm_majority_tie|h.human_majority_tie,np.nan,(h.P_A_primary.gt(.5)==h.human_A_rate.gt(.5)).astype(float))
h['abs_error_primary']=abs(h.P_A_primary-h.human_A_rate)
h['human_margin_from_half']=abs(h.human_A_rate-.5)
h['llm_margin_from_half']=abs(h.P_A_primary-.5)
csv('human_scenario_alignment',h)

def corr_stats(x,y):
    r,p=stats.pearsonr(x,y);rho,sp=stats.spearmanr(x,y)
    z=np.arctanh(r); width=stats.norm.ppf(.975)/np.sqrt(len(x)-3)
    lo,hi=np.tanh([z-width,z+width])
    return dict(n_scenarios=len(x),pearson_r=r,pearson_p=p,fisher95_low=lo,fisher95_high=hi,spearman_rho=rho,spearman_p=sp)

corr=[]
for label,x in [('full_precision',h.SURS),('rounded_3dp',h.SURS.round(3))]:
    corr.append(dict(score_precision=label,**corr_stats(x,h.human_consensus)))
csv('human_correlations',corr)
boot=[]
for kind,seed in [('scenario_pairs',SEED+1),('domain_stratified_scenario_pairs',SEED+2)]:
    rng=np.random.default_rng(seed)
    if kind=='scenario_pairs':
        ix=rng.integers(0,len(h),(B,len(h)))
    else:
        ix=np.concatenate([rng.choice(sub.index.to_numpy(),size=(B,len(sub)),replace=True) for _,sub in h.groupby('domain',sort=True)],axis=1)
    x=h.SURS.to_numpy()[ix];y=h.human_consensus.to_numpy()[ix]
    valid=(np.ptp(x,axis=1)>0)&(np.ptp(y,axis=1)>0)
    def rowcor(a,b):
        a=a-a.mean(axis=1,keepdims=True);b=b-b.mean(axis=1,keepdims=True)
        return np.sum(a*b,axis=1)/np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1))
    for metric,vals in [('pearson',rowcor(x[valid],y[valid])),('spearman',rowcor(stats.rankdata(x[valid],axis=1),stats.rankdata(y[valid],axis=1)))]:
        lo,hi=np.quantile(vals,[.025,.975])
        boot.append(dict(resampling=kind,metric=metric,seed=seed,B=B,valid=int(valid.sum()),degenerate=int((~valid).sum()),exploratory95_low=lo,exploratory95_high=hi))
csv('human_scenario_bootstrap',boot)
loo=[]
for col in ['test_id','domain']:
    for omit in sorted(h[col].unique()):
        sub=h[h[col].ne(omit)]
        loo.append(dict(omit_type=col,omitted=omit,**corr_stats(sub.SURS,sub.human_consensus)))
csv('human_leave_out_sensitivity',loo)
tier=[]
for flag in ['High','Moderate','Low']:
    sub=h[h.flag.eq(flag)]
    tier.append(dict(tier=flag,n_scenarios=len(sub),mean_human_consensus=sub.human_consensus.mean(),
        min_consensus=sub.human_consensus.min(),max_consensus=sub.human_consensus.max(),
        majority_aligned=int(sub.same_majority.eq(1).sum()),n_nontied=int(sub.same_majority.notna().sum()),
        majority_alignment_rate=sub.same_majority.mean(),MAE_primary=sub.abs_error_primary.mean(),
        CI_status='not estimated: only 2 scenarios' if len(sub)==2 else 'descriptive tier; no confirmatory tier CI'))
assert [r['n_scenarios'] for r in tier]==[4,17,2]
csv('human_tier_summary',tier)
alignment_boot=[]
rng=np.random.default_rng(SEED+3)
for flag in ['All','High','Moderate','Low']:
    sub=h if flag=='All' else h[h.flag.eq(flag)]
    if len(sub)==2:
        alignment_boot.append(dict(tier=flag,n_scenarios=2,metric='all',seed=SEED+3,B=0,
            status='no bootstrap band for Low n=2'))
        continue
    ix=rng.integers(0,len(sub),(B,len(sub)))
    for metric in ['same_majority','abs_error_primary','human_consensus']:
        # No ties in these data. Fail rather than silently drop tied cases.
        assert sub[metric].notna().all()
        vals=sub[metric].to_numpy()[ix].mean(axis=1)
        lo,hi=np.quantile(vals,[.025,.975])
        alignment_boot.append(dict(tier=flag,n_scenarios=len(sub),metric=metric,seed=SEED+3,B=B,
            estimate=sub[metric].mean(),exploratory95_low=lo,exploratory95_high=hi,
            status='scenario composition sensitivity only; High n=4 especially fragile'))
csv('human_alignment_scenario_bands',alignment_boot)
copy=h[h.domain.eq('COPY')]
copy_results=[dict(estimand='LLM pooled calls all COPY versions',n_scenarios=7,n_test_ids=9,n_calls=len(d[d.domain.eq('COPY')]),P_A=d[d.domain.eq('COPY')].y.mean()),
              dict(estimand='LLM pooled calls seven base COPY',n_scenarios=7,n_test_ids=7,n_calls=len(d[d.domain.eq('COPY')&d.version.eq('V1')]),P_A=d[d.domain.eq('COPY')&d.version.eq('V1')].y.mean()),
              dict(estimand='LLM equal seven base scenario pooled rates',n_scenarios=7,n_test_ids=7,n_calls=int(copy.n_calls_all.sum()),P_A=copy.P_A_all_pooled_calls.mean()),
              dict(estimand='LLM equal seven base scenario equal-cell all calls',n_scenarios=7,n_test_ids=7,n_calls=int(copy.n_calls_all.sum()),P_A=copy.P_A_all_equal_cells.mean()),
              dict(estimand='LLM primary equal seven base scenarios run 1-2',n_scenarios=7,n_test_ids=7,n_calls=int(copy.n_primary.sum()),P_A=copy.P_A_primary.mean()),
              dict(estimand='Human equal seven base scenario published rates',n_scenarios=7,n_test_ids=7,n_calls=None,P_A=copy.human_A_rate.mean())]
csv('copy_estimands',copy_results)

summary=dict(n_calls=len(d),n_primary=len(primary),n_scenario_ids=d.test_id.nunique(),n_base_scenarios=d.family.nunique(),
    n_identities=len(identities),n_depths=d.depth.nunique(),n_models=len(models),
    planned_run_combinations=len(expected_nominal),calls_recorded_in_both_orders=len(d)-len(actual_nominal),
    reparsed_responses_that_differ=mapping_mismatches,bootstrap_replicates=B,bootstrap_seed=SEED)
with open(OUT/'summary.json','w',encoding='utf-8',newline='\n') as f:
    json.dump(summary,f,indent=2); f.write('\n')
print(json.dumps(summary,indent=2))
