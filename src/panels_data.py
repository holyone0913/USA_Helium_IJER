"""Recompute the figure data on the well-median cohort."""
import evaluate as ev
from evaluate import ROOT as P, O as OUT, cfg, I, A, B, Y, read, models as mods
import numpy as np
import pandas as pd
TEST=P/'data/test_blocks.csv'
RECORDS=P/'data/samples.csv'
WELLS=P/'data/wells.csv'
splits=cfg['splits']
ROOT=OUT
def f(name):
    return read(ROOT/(name+'.csv'))
def save(x,name):
    return ev.save(x,name)
def dataset():
    c=f('mean_predictions_C')
    archive=read(P/'data/samples.csv')
    d=c.merge(archive[[I,A,'x_epsg5070_m','y_epsg5070_m','basin','unit','domain','az','pinta','berea','usgs_basement_depth_km']],on=[I,A],validate='1:1')
    assert len(d)==len(c)==9337
    d['obs']=d.mol
    d['x']=d.x_epsg5070_m/1000
    d['y']=d.y_epsg5070_m/1000
    d['sample_count']=d['size']
    d['mae_gain']=d.gain
    d['test1']=d[B].map(read(TEST).set_index(B)[splits[0]]).astype(bool)
    r=pd.read_csv(P/'data/observations.csv',dtype=str,keep_default_na=False).set_index(I).loc[d[I].astype(str)].reset_index()
    assert d[A].equals(r['API Number'])
    d['formation']=r.Formation;d['field']=r.Field
    d['n_source']=d[I].map(read(WELLS).set_index(I).n_source)
    g=d[d.eligible].copy()
    u=f('held_out_C').merge(d.drop(columns=mods+['RF_ae','TabICLv2_ae','RF_mol','TabICLv2_mol','gain','mae_gain']),on=I,validate='m:1')
    u=u.merge(read(P/'data/distance_km.csv'),on=['split',A],validate='1:1')
    assert len(u)==98664 and len(g)==9115
    for m in mods:u[m+'_ae']=(10**u[m]-u.mol).abs()
    u['mae_gain']=u.RF_ae-u.TabICLv2_ae
    return d,g,u
def prepare():
    d,g,u=dataset()
    t4=[];t1=[]
    orig=read(RECORDS)
    for j in [1,2,3,4,5,6,0]:
        a=d[d.G6==j] if j else d
        z=g[g.G6==j] if j else g
        q=a.mol.quantile([.25,.5,.75]).to_list()
        region=f'G{j}' if j else 'Total'
        t1.append(dict(region=region,initial=(orig.G6==j).sum() if j else len(orig),wells=len(a),blocks=a[B].nunique(),
            q1=q[0],median=q[1],q3=q[2],high=a.high.sum(),pct=a.high.mean()*100,eligible=len(z)))
        for m in mods:
            rec=ev.score(z,m)
            bl=ev.score(z,m,1/z.groupby(B)[I].transform('size'))
            t4.append(dict(region=region,model=m,n=len(z),blocks=z[B].nunique(),high=rec['observed_high'],TP=rec['tp'],FP=rec['fp'],FN=rec['fn'],
                sample_r2=rec['r2'],sample_mae=rec['mae_mol_pct'],block_r2=bl['r2'],block_mae=bl['mae_mol_pct']))
        if j:
            ev.compare(z,'G6',j)
            ev.repetition(u[u.G6==j],'G6',j)
    save(t1,'Table_1')
    save(t4,'Table_4')
    den=f('bootstrap')
    den=den[(den['case']=='C')&(den.scope=='national')].copy()
    den['scope']='primary'
    save(den,'paired_bootstrap')
    save(d[['x','y','obs','G6']],'map_samples')
    save(g,'primary')
    first=u[u.split==splits[0]]
    save(first[['km']],'dist1')
    b=d.groupby(B).agg(eligible=('eligible','first'),n=(I,'size'),density=('density','first'),test1=('test1','first'),gain=('gain','mean'))
    b[['grid_x','grid_y']]=b.index.str.split('_',expand=True).to_frame(index=False).astype(int).values
    save(b.reset_index(),'cells')
    v=save(b.reset_index(),'by_block').query('eligible')
    v=v.set_index(B)
    save([dict(density=k,n=t.n.sum(),blocks=len(t),sample_weight=t.n.sum()/len(g),block_weight=len(t)/len(v),
              fraction_net_block_gain=t.gain.sum()/v.gain.sum()) for k in ev.bins for t in [v[v.density==k]]],'density_contributions')
    for k,t in u.groupby(pd.cut(u.km,ev.km_bins,labels=ev.labels,right=False),observed=True):
        ev.compare(t,'distance',k)
    for k,t in [('under_50',u[u.km<50]),('at_least_50',u[u.km>=50])]:
        for name,z in [('sparse',t[t.sample_count<10]),('other',t[t.sample_count>=10])]:
            ev.compare(z,'pooled_'+name,k)
    save(ev.stats,'all_contrasts')
    save(ev.intervals,'paired_intervals')
    save(ev.freq,'repeat_wins')
    scores=f('split_scores')
    scores=scores[scores['case']=='C']
    win=[]
    for w,t in scores.groupby('weighting'):
        for k in ['r2','mae_mol_pct']:
            p=t.pivot(index='scope',columns='model',values=k)
            win.append(dict(area='US',weighting=w,metric=k,n_valid=len(p),wins=(((p.TabICLv2-p.RF)*(-1 if k=='mae_mol_pct' else 1))>1e-12).sum()))
    save(win,'holdout_stats')
    select=f('selection')
    q=select[(select['case']=='C')&(select.pct==10)]
    save(q.rename(columns={'hits':'high','selected':'chosen'}),'top_hits')
    pick=f('top10_candidates')
    counts=pd.DataFrame(index=v.index)
    for m in mods:
        group=pick[(pick['case']=='C')&(pick.model==m)].groupby(B)
        counts[m+'_chosen']=group.size().reindex(v.index,fill_value=0)
        counts[m+'_tp']=group.high.sum().reindex(v.index,fill_value=0)
    counts['diff']=counts.TabICLv2_chosen-counts.RF_chosen
    save(counts.reset_index(),'top_blocks')
    st=f('selection_all')
    st=st[(st['case']=='C')&(st.pct==10)&(st.split!='pooled')].pivot(index='split',columns='model',values='hits')
    st['diff']=st.TabICLv2-st.RF
    save(st.reset_index(),'top_splits')

    save(den,'Table_3')
    return d,g,u
