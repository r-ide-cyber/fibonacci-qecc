"""Analysis orchestration, reproducible output, and fixed-stratum figures."""
from pathlib import Path
import json
import warnings
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sequence_core import select_pairs, benchmark, build_features
from sequence_integration import BASE, STRATA, METRICS, load_summary, correlations, ranking, pair_categories, pattern_features, pattern_by_geometry


def connect_previous(features, config):
    summary=features['summary']; tables={}
    if config['LOAD_PREVIOUS_RESULTS']:
        for kind,key in [('kl','KL_RESULT_PATH'),('leakage','LEAKAGE_RESULT_PATH'),('collision','COLLISION_RESULT_PATH'),('expected','EXPECTED_COLLISION_RESULT_PATH')]:
            path=config.get(key)
            tables[kind]=load_summary(path,kind,summary,config.get('CSV_COLUMN_MAPS',{}).get(kind)) if path else pd.DataFrame()
        tables['patterns']=pattern_features(config['ERASURE_PATTERN_RESULT_PATH'],summary,features['inflated'],config.get('MAX_PATTERN_ROWS',50000)) if config.get('ERASURE_PATTERN_RESULT_PATH') else pd.DataFrame()
    else:tables={k:pd.DataFrame() for k in ['kl','leakage','collision','expected','patterns']}
    # Geometry has no erasure domain; only unambiguous one-row-per-code metrics
    # can be attached to performance. Expected counts remain domain-specific.
    kl=tables['kl']
    geometry=tables['collision']
    if not kl.empty and not geometry.empty:
        cols=[c for c in ['d_cross','ell_cross_min','low_weight_pair_fraction','low_weight_large_span_pair_fraction','low_weight_max','large_span_min'] if c in geometry]
        g=geometry[BASE+cols]
        if g.duplicated(BASE).any():raise ValueError('Multiple geometry thresholds for same code: select one before merging.')
        kl=kl.merge(g,on=BASE,how='left',validate='many_to_one')
    exp=tables['expected']
    if not kl.empty and not exp.empty:
        keys=BASE+[c for c in ['erasure_size','domain_mode','window_size','window_start'] if c in kl and c in exp]
        cols=[c for c in ['expected_cross_collision_arbitrary','expected_cross_collision_contiguous'] if c in exp]
        e=exp[keys+cols]
        if e.duplicated(keys).any():raise ValueError('Ambiguous expected collision protocol.')
        kl=kl.merge(e,on=keys,how='left',validate='many_to_one')
    tables['kl']=kl
    corr_frames=[correlations(tables[k]) for k in ['kl','leakage','collision','expected']]
    tables['correlations']=pd.concat([f for f in corr_frames if not f.empty],ignore_index=True) if any(not f.empty for f in corr_frames) else correlations(pd.DataFrame())
    tables['ranking']=ranking(tables['correlations'])
    tables['categories']=pair_categories(kl,config.get('HIGH_RATE_THRESHOLD',.9),config.get('LOW_RATE_THRESHOLD',.5))
    tables['pattern_geometry']=pattern_by_geometry(tables['patterns'])
    # Collision-vs-gap uses separate target/feature roles and the same strata.
    tables['gap_collision_correlations']=pd.DataFrame()
    if not kl.empty and 'gap_KL' in kl:
        collision_names=[c for c in ['low_weight_pair_fraction','expected_cross_collision_arbitrary','d_cross'] if c in kl]
        pieces=[]
        for name in collision_names:
            f=kl.copy();f['mean_Delta_collision_proxy']=f[name]
            r=correlations(f,['gap_KL']);r=r[r.feature_name.eq('mean_Delta_collision_proxy')].copy();r['feature_name']=name;pieces.append(r)
        if pieces:tables['gap_collision_correlations']=pd.concat(pieces,ignore_index=True)
    return tables


def _empty(ax,message):
    ax.text(.5,.5,message,ha='center',va='center',transform=ax.transAxes,wrap=True,color='#536779');ax.set_xticks([]);ax.set_yticks([])


def _slice(frame,n,m=None):
    if frame.empty:return frame
    f=frame[frame.inflation_n.eq(n)] if 'inflation_n' in frame else frame
    if m is not None and 'erasure_size' in f:f=f[f.erasure_size.eq(m)]
    return f


def make_figures(features,tables,config):
    plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'font.size':10})
    n=config.get('PLOT_INFLATION_N',config['INFLATION_LIST'][0]);m=config.get('PLOT_ERASURE_SIZE',2)
    figs={}
    def line_plot(frame,x,y,title,name):
        fig,ax=plt.subplots(figsize=(8,4.8));f=_slice(frame,n)
        if f.empty:_empty(ax,'No matching feature data')
        else:
            for pid,g in f.groupby('pair_id',sort=False):ax.plot(g[x],g[y],marker='.',label=pid)
            if f.pair_id.nunique()<=8:ax.legend(fontsize=7,loc='best')
        ax.set(xlabel=x,ylabel=y,title=title+f' | n={n}');fig.tight_layout();figs[name]=fig
    sub=features['substrings']
    if not sub.empty:
        sub=sub.groupby(BASE+['substring_length'],as_index=False).frequency_difference.sum();sub['Delta_substring']=sub.frequency_difference/2
    line_plot(sub,'substring_length','Delta_substring','Local substring mismatch','substring_difference')
    line_plot(features['C2'],'distance_d','Delta_C2','Two-point correlation mismatch','C2_difference')
    c3=_slice(features['C3'],n);pids=list(c3.pair_id.unique())[:8] if not c3.empty else []
    fig,axes=plt.subplots(max(1,(len(pids)+2)//3),min(3,max(1,len(pids))),figsize=(12,max(4,3.8*((len(pids)+2)//3))),squeeze=False)
    for ax in axes.flat:ax.set_visible(False)
    if not pids:axes.flat[0].set_visible(True);_empty(axes.flat[0],'C3 disabled, skipped, or unavailable')
    vmax=max(float(c3.Delta_C3.max()),1e-12) if len(c3) else 1
    for ax,pid in zip(axes.flat,pids):
        ax.set_visible(True);g=c3[c3.pair_id.eq(pid)];D=int(g.d2.max());z=np.full((D+1,D+1),np.nan)
        for r in g.itertuples():z[int(r.d1),int(r.d2)]=r.Delta_C3
        im=ax.imshow(z,origin='lower',vmin=0,vmax=vmax,cmap='magma',interpolation='nearest');ax.set(xlabel='d2',ylabel='d1',title=pid);ax.grid(False);fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle(f'Three-point mismatch | n={n} | common color scale');fig.tight_layout();figs['C3_difference_heatmap']=fig
    def scatter(frame,x,y,title,name,use_m=True):
        f=_slice(frame,n,m if use_m else None)
        if not f.empty and x in f and y in f:f=f.dropna(subset=[x,y])
        else:f=pd.DataFrame()
        grouping=[c for c in STRATA if c in f and c not in ['inflation_n','N','seed_length','k0','k1']]
        groups=list(f.groupby(grouping,dropna=False,sort=False)) if len(f) and grouping else [(None,f)]
        fig,axes=plt.subplots(1,min(4,max(1,len(groups))),figsize=(6.5*min(4,max(1,len(groups))),5.4),squeeze=False)
        for ax,(key,g) in zip(axes.flat,groups[:4]):
            if g.empty:_empty(ax,'No imported measurements for this comparison')
            else:
                ax.scatter(g[x],g[y],s=50,alpha=.7,c='#136f85',edgecolors='white')
                if len(g)<=8:
                    labels={}
                    for j,(_,r) in enumerate(g.iterrows()):labels.setdefault((round(r[x],12),round(r[y],12)),[]).append(str(j+1))
                    for (xx,yy),label in labels.items():ax.annotate(','.join(label),(xx,yy),xytext=(5,4),textcoords='offset points',fontsize=8)
            meta=dict(zip(grouping,key if isinstance(key,tuple) else (key,))) if key is not None else {}
            compact=[]
            for k,alias in [('domain_mode','domain'),('window_size','W'),('window_start','start'),('erasure_type','type'),('calculation_mode','mode'),('calculation_mode_contiguous','contig')]:
                if k in meta:compact.append(f'{alias}={meta[k]}')
            subtitle=textwrap.fill('; '.join(compact),width=60)
            NN=f', N={int(g.N.iloc[0])}' if len(g) and 'N' in g else ''
            ax.set(xlabel=x,ylabel=y,title=title+f'\nn={n}'+NN+(f', m={m}' if use_m else '')+'\n'+subtitle)
        if len(groups)>4:fig.suptitle('First 4 protocol groups shown; all values are in the CSV tables.',fontsize=9)
        fig.tight_layout();figs[name]=fig
    scatter(tables['kl'],'long_range_Delta_C2','R_KL_arbitrary','Long-range statistics vs arbitrary KL','feature_vs_arbitrary_KL')
    scatter(tables['kl'],'short_range_Delta_C2','R_KL_contiguous','Local statistics vs contiguous KL','feature_vs_contiguous_KL')
    scatter(tables['kl'],'mean_Delta_C3','R_KL_arbitrary','C3 mismatch vs arbitrary KL','C3_vs_arbitrary_KL')
    scatter(tables['patterns'],'Delta_pattern','D_Z','Classical pattern mismatch vs quantum D_Z','pattern_vs_DZ')
    scatter(tables['leakage'],'mean_Delta_C2','mean_I_RE','Sequence mismatch vs information leakage','feature_vs_leakage')
    scatter(tables['collision'],'long_range_Delta_C2','d_cross','Sequence statistics vs cross distance','feature_vs_collision',False)
    scatter(tables['kl'],'range_contrast_C2','gap_KL','Range contrast vs KL performance gap','feature_vs_gap')
    scatter(tables['expected'],'mean_Delta_C3','expected_cross_collision_arbitrary','C3 vs expected cross collision count','C3_vs_expected_collision')
    scatter(tables['collision'],'mean_Delta_substring','ell_cross_min','Local statistics vs minimum cyclic span','substring_vs_span',False)
    # Finite-size trajectories within pair, absolute feature range held fixed.
    fig,axes=plt.subplots(1,3,figsize=(14,4.4))
    for ax,col in zip(axes,['long_range_Delta_C2','mean_Delta_C3','mean_Delta_substring']):
        for pid,g in features['summary'].groupby('pair_id'):ax.plot(g.N,g[col],'.-',label=pid)
        ax.set(xlabel='N',ylabel=col,title='Within-pair scaling')
    fig.tight_layout();figs['finite_size_features']=fig
    # Direct m=2/3 comparison retains pattern trial weights and domain labels.
    geometry=tables['pattern_geometry']
    for order in [2,3]:
        g=geometry[geometry.erasure_size.eq(order)] if len(geometry) else geometry
        scatter(g,f'Delta_C{order}','KL_correctable',f'm={order}: correlation vs KL rate','m'+str(order)+'_feature_vs_KL',False)
    if config['SAVE_FIGURES']:
        directory=Path(config.get('FIGURE_DIR','figures'));directory.mkdir(parents=True,exist_ok=True)
        for name,fig in figs.items():fig.savefig(directory/(name+'.png'),dpi=160,bbox_inches='tight')
    # Keep objects for explicit notebook display without an automatic duplicate gallery.
    for fig in figs.values():plt.close(fig)
    return figs


def save_results(pairs,features,tables,config):
    if not config['SAVE_RESULTS']:return
    out=Path(config.get('RESULT_DIR','results'));out.mkdir(parents=True,exist_ok=True)
    names={'summary':'sequence_features_summary','C2':'sequence_features_C2','C3':'sequence_features_C3','substrings':'sequence_features_substrings','higher':'sequence_features_higher','structure':'sequence_features_structure_factor','runs':'sequence_features_runs','benchmark':'benchmark','sizes':'inflation_sizes'}
    pairs.to_csv(out/'logical_pairs.csv',index=False)
    for k,name in names.items():
        frame=features[k]
        if len(frame.columns)==0:frame=pd.DataFrame(columns=BASE+['status'])
        frame.to_csv(out/(name+'.csv'),index=False)
    names={'patterns':'sequence_features_erasure_patterns','correlations':'sequence_feature_correlations','ranking':'feature_ranking','kl':'features_with_KL','leakage':'features_with_leakage','collision':'features_with_collision','expected':'features_with_expected_collisions','categories':'pair_categories','pattern_geometry':'pattern_geometry_comparison','gap_collision_correlations':'gap_collision_correlations'}
    for k,name in names.items():
        frame=tables[k]
        if len(frame.columns)==0:frame=pd.DataFrame(columns=BASE+['status'])
        frame.to_csv(out/(name+'.csv'),index=False)
    (out/'configuration.json').write_text(json.dumps(config,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    (out/'runtime_versions.json').write_text(json.dumps({'numpy':np.__version__,'pandas':pd.__version__},indent=2))


def findings(features,tables,config):
    s=features['summary'];n=config.get('PLOT_INFLATION_N',config['INFLATION_LIST'][0]);m=config.get('PLOT_ERASURE_SIZE',2)
    lines=[f"{s.pair_id.nunique()} logical pair(s), {s.inflation_n.nunique()} inflation values; N={sorted(s.N.unique().tolist())}.",
           f"Density sanity check: maximum mismatch = {s.density_difference.max():.3g}."]
    r=_slice(tables['ranking'],n,m)
    r=r[r.Spearman.notna()] if not r.empty else r
    if r.empty:lines.append('No estimable across-pair arbitrary-KL correlation in the selected stratum. Missing/constant data are not evidence of no relationship.')
    else:
        primary=r[~r.feature_name.str.endswith('_Delta_S')]
        top=primary.iloc[0] if len(primary) else r.iloc[0]
        lines.append(f"Descriptive candidate at n={n}, m={m}: {top.feature_name}, Spearman={top.Spearman:.3f}, Pearson={top.Pearson:.3f}, pairs={int(top.sample_size)}. This is exploratory and not a validated predictor.")
    lines.append('Only existing performance CSVs were read; no KL, information leakage, or collision geometry was recomputed.')
    lines.append('Fixed-distance cutoffs probe a smaller fraction of the ring as N grows. Missing long-range shapes are NA; vanishing local mismatch alone does not establish arbitrary-erasure correction.')
    return '\n'.join(lines)
