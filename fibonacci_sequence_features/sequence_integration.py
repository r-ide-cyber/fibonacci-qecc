"""Strict CSV adapters and descriptive, fixed-size across-pair comparisons."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sequence_core import pair_identity, inflate, validate_pair, checked_sites, relative_positions, pattern_mismatch, correlation, max_ring_distance

IDENTITY=['pair_id','seed_0','seed_1','inflation_n','N']
BASE=['pair_id','inflation_n','N']
STRATA=['inflation_n','N','seed_length','k0','k1','erasure_size','window_size','window_start','domain_mode',
        'calculation_mode','calculation_mode_contiguous','erasure_type','source_table','random_seed','low_weight_max','large_span_min']
METRICS=['R_KL_contiguous','R_KL_arbitrary','gap_KL','mean_I_RE','max_I_RE','mean_D_Z','mean_D_X',
         'd_cross','ell_cross_min','low_weight_pair_fraction','low_weight_large_span_pair_fraction',
         'expected_cross_collision_arbitrary','expected_cross_collision_contiguous']


def read_checked_csv(path, features, column_map=None):
    path=Path(path)
    if not path.exists():
        warnings.warn(f'Missing prior CSV: {path}. No performance calculation will be started.')
        return pd.DataFrame()
    frame=pd.read_csv(path,dtype=str).rename(columns=column_map or {})
    if not len(frame): return frame
    required={'seed_0','seed_1','inflation_n','N'}
    if not required<=set(frame):
        raise ValueError(f'{path}: require explicit seed_0, seed_1, inflation_n, N; pair_id alone is unsafe.')
    frame['source_pair_id']=frame.get('pair_id',pd.Series(index=frame.index,dtype=str))
    ids=[]
    for r in frame[['seed_0','seed_1','inflation_n','N']].drop_duplicates().to_dict('records'):
        validate_pair(r['seed_0'],r['seed_1'])
        n=int(r['inflation_n']); N=int(r['N'])
        if str(n)!=r['inflation_n'] or str(N)!=r['N']: raise ValueError('n and N must be integers.')
        if len(inflate(r['seed_0'],n))!=N or len(inflate(r['seed_1'],n))!=N:
            raise ValueError(f'{path}: inflation_n/N inconsistent with seed.')
    frame['pair_id']=[pair_identity(a,b) for a,b in zip(frame.seed_0,frame.seed_1)]
    # Canonical IDs may replace legacy catalogue indices, but never infer a seed.
    for c in frame:
        if c in ['pair_id','source_pair_id','seed_0','seed_1','pattern']:continue
        nonnull=frame[c].dropna()
        if len(nonnull) and set(nonnull)<={'True','False','true','false'}:
            frame[c]=frame[c].map({'True':True,'False':False,'true':True,'false':False})
        elif len(nonnull):
            numeric=pd.to_numeric(frame[c],errors='coerce')
            if numeric.notna().sum()==len(nonnull):frame[c]=numeric
    frame=frame.rename(columns={'erasure_domain_mode':'domain_mode'})
    frame['source_table']=path.name
    valid=features[BASE].drop_duplicates()
    frame=frame.merge(valid,on=BASE,how='inner',validate='many_to_one')
    if not len(frame):warnings.warn(f'{path.name}: no matching pair/n/N in current run.')
    return frame


def attach_features(prior, features):
    if prior.empty:return pd.DataFrame()
    right=features.drop(columns=['seed_0','seed_1'],errors='ignore')
    if right.duplicated(BASE).any():raise ValueError('Feature identity is not unique.')
    overlap=(set(prior)&set(right))-set(BASE)
    # Metadata appearing on both sides must agree, not silently acquire suffixes.
    for col in overlap:
        check=prior[BASE+[col]].merge(right[BASE+[col]],on=BASE,suffixes=('_prior','_feature'))
        if not (check[col+'_prior'].fillna('__NA__').astype(str)==check[col+'_feature'].fillna('__NA__').astype(str)).all():
            raise ValueError(f'Conflicting metadata or feature: {col}')
    return prior.drop(columns=list(overlap)).merge(right,on=BASE,how='left',validate='many_to_one')


def adapt_summary(frame, kind):
    if frame.empty:return frame
    frame=frame.copy()
    if 'domain_mode' not in frame:
        if 'window_size' in frame:
            frame['domain_mode']=np.where(frame.window_size==frame.N,'full_ring','window')
        else:frame['domain_mode']='unspecified'
    if 'window_size' not in frame:frame['window_size']=frame.N
    if 'window_start' not in frame:frame['window_start']=np.where(frame.domain_mode.eq('full_ring'),0,-1)
    frame['window_start']=frame.window_start.fillna(-1)
    if kind=='kl' and 'R_KL_arbitrary' not in frame:
        rate=next((c for c in ['R_KL','KL_success_rate'] if c in frame),None)
        if rate is None or 'erasure_type' not in frame:raise ValueError('KL CSV needs wide R_KL_* or erasure_type + R_KL/KL_success_rate.')
        keys=BASE+[c for c in ['seed_0','seed_1','erasure_size','window_size','window_start','domain_mode','source_table','random_seed'] if c in frame]
        if 'erasure_size' not in keys:raise ValueError('KL summary must state erasure_size.')
        parts=[]
        for mode in ['contiguous','arbitrary']:
            sub=frame[frame.erasure_type.eq(mode)].copy()
            if sub.duplicated(keys).any():raise ValueError('Duplicate KL protocols/rows; select one explicit protocol CSV before joining.')
            keep=keys+[rate]+[c for c in ['calculation_mode','n_trials','n_unique_patterns','population_patterns',rate+'_low',rate+'_high'] if c in sub]
            sub=sub[keep].rename(columns={c:f'{c}_{mode}' for c in keep if c not in keys})
            sub=sub.rename(columns={f'{rate}_{mode}':f'R_KL_{mode}'})
            parts.append(sub)
        frame=parts[0].merge(parts[1],on=keys,how='outer',validate='one_to_one')
        if 'calculation_mode_arbitrary' in frame:frame['calculation_mode']=frame.calculation_mode_arbitrary
    if kind=='kl':
        if 'erasure_size' not in frame:raise ValueError('KL summary must state erasure_size.')
        if 'calculation_mode' not in frame:frame['calculation_mode']='unspecified'
        if {'R_KL_contiguous','R_KL_arbitrary'}<=set(frame):frame['gap_KL']=frame.R_KL_contiguous-frame.R_KL_arbitrary
    return frame


def load_summary(path,kind,features,column_map=None):
    frame=read_checked_csv(path,features,column_map)
    return attach_features(adapt_summary(frame,kind),features)


def feature_columns(frame):
    return [c for c in frame if c.startswith(('Delta_substring_','mean_Delta_','max_Delta_','short_range_Delta_','long_range_Delta_')) or c in ['mean_run_length_difference','aggregate_feature_score','range_contrast_C2']]


def correlations(frame, targets=None):
    columns=['feature_name','target','Pearson','Spearman','sample_size','n_unique_seeds','status','inference_note']
    if frame.empty:return pd.DataFrame(columns=columns)
    group=[c for c in STRATA if c in frame]
    features=feature_columns(frame)
    targets=targets or [c for c in METRICS if c in frame]
    out=[]
    for key,g in frame.groupby(group,dropna=False,sort=False):
        key=key if isinstance(key,tuple) else (key,); metadata=dict(zip(group,key))
        if g.pair_id.duplicated().any():
            warnings.warn(f'Duplicate pairs within stratum {metadata}; correlation skipped, no arbitrary averaging.')
            continue
        for target in targets:
            for feature in features:
                data=g[[feature,target,'pair_id','seed_0','seed_1']].copy()
                for col in [feature,target]:data[col]=pd.to_numeric(data[col],errors='coerce')
                data=data[np.isfinite(data[feature]) & np.isfinite(data[target])]
                n=len(data); r=rho=np.nan
                if n<3:status='too_few_pairs'
                elif data[feature].max()-data[feature].min()<=1e-12 or data[target].max()-data[target].min()<=1e-12:status='constant_or_numerical_zero'
                else:
                    status='descriptive_only'
                    r=float(data[feature].corr(data[target]))
                    # Equal rational/FFT values may differ at machine epsilon.
                    rho=float(data[feature].round(12).rank(method='average').corr(data[target].round(12).rank(method='average')))
                n_seeds=len(set(data.seed_0)|set(data.seed_1))
                out.append(dict(metadata,feature_name=feature,target=target,Pearson=r,Spearman=rho,sample_size=n,
                                n_unique_seeds=n_seeds,status=status,inference_note='Shared seeds: pairs are dependent; no iid p-values, no causal or validated predictive claim.'))
    return pd.DataFrame(out,columns=list(dict.fromkeys(group+columns)))


def ranking(corr):
    if corr.empty:return corr.copy()
    out=corr[corr.target.eq('R_KL_arbitrary')].copy()
    out['feature_family']=np.where(out.feature_name.str.endswith('_Delta_S'),'auxiliary_fourier','sequence_statistics')
    out['abs_Spearman']=out.Spearman.abs()
    return out.sort_values('abs_Spearman',ascending=False,na_position='last')


def pair_categories(frame, high=.9, low=.5):
    if frame.empty or not {'R_KL_contiguous','R_KL_arbitrary'}<=set(frame):return pd.DataFrame()
    f=frame.copy()
    f['category']=np.select([f.R_KL_contiguous.ge(high)&f.R_KL_arbitrary.le(low),f.R_KL_contiguous.ge(high)&f.R_KL_arbitrary.ge(high)],['contiguous_strong_arbitrary_weak','both_strong'],default='other')
    return f


def parse_positions(raw,N):
    if isinstance(raw,str):raw=json.loads(raw)
    return checked_sites(raw,int(N))


def pattern_features(path,features,inflated,max_rows=50000):
    frame=read_checked_csv(path,features)
    if frame.empty:return pd.DataFrame(columns=IDENTITY+['erasure_size','erasure_positions_relative','Delta_pattern','KL_diagonal','KL_offdiagonal','KL_correctable','I_RE','D_Z','D_X'])
    positions=next((c for c in ['erasure_positions','erasure_positions_relative'] if c in frame),None)
    if positions is None:raise ValueError('Pattern CSV requires exact erasure_positions JSON list; do not infer E from size.')
    if len(frame)>max_rows:
        warnings.warn('Pattern feature row budget exceeded: skipped entire table, no biased prefix sample.');return pd.DataFrame()
    cache={};out=[]
    for r in frame.to_dict('records'):
        N=int(r['N']); n=int(r['inflation_n']);E=parse_positions(r[positions],N)
        if int(r['erasure_size'])!=len(E):raise ValueError('erasure_size does not match positions.')
        relative=relative_positions(E,N);key=(r['pair_id'],n,relative)
        if key not in cache:
            x,y=inflated[r['pair_id'],n]
            val=dict(Delta_pattern=pattern_mismatch(x,y,E),distance_d=np.nan,d1=np.nan,d2=np.nan,Delta_C2=np.nan,Delta_C3=np.nan)
            if len(E)==2:
                d=min(E[1]-E[0],N-(E[1]-E[0]));val.update(distance_d=d,Delta_C2=abs(correlation(x,(0,d))-correlation(y,(0,d))))
            if len(E)==3:
                val.update(d1=relative[1],d2=relative[2],Delta_C3=abs(correlation(x,relative)-correlation(y,relative)))
            cache[key]=val
        r.update(cache[key]);r['erasure_positions_relative']=json.dumps(relative);r['erasure_positions']=json.dumps(E)
        # Useful rigorous necessary-condition check; never upgrade to success.
        if r.get('KL_diagonal') is True and r['Delta_pattern']>1e-10:raise ValueError('Imported KL_diagonal conflicts with classical pattern mismatch.')
        if pd.notna(r.get('D_Z',np.nan)) and r['Delta_pattern']>float(r['D_Z'])+1e-9:raise ValueError('Imported D_Z violates classical measurement bound (check convention or identity).')
        out.append(r)
    return pd.DataFrame(out)


def pattern_by_geometry(patterns):
    if patterns.empty:return pd.DataFrame()
    outputs=[]
    for m,shape in [(2,['distance_d']),(3,['d1','d2'])]:
        f=patterns[patterns.erasure_size.eq(m)]
        if f.empty:continue
        keys=BASE+['erasure_size']+[c for c in ['domain_mode','window_size','erasure_type','calculation_mode','source_table'] if c in f]+shape
        vals=[c for c in ['Delta_pattern','Delta_C2','Delta_C3','KL_correctable','I_RE','D_Z','D_X'] if c in f]
        grouped=f.groupby(keys,dropna=False)[vals].mean().reset_index()
        grouped['number_of_trials']=f.groupby(keys,dropna=False).size().to_numpy()
        outputs.append(grouped)
    return pd.concat(outputs,ignore_index=True) if outputs else pd.DataFrame()
