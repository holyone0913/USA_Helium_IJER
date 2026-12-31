"""Paired performance at 0.30 mol%, fixed-budget screening and regional results."""
import warnings
warnings.filterwarnings('ignore',message="The 'float_precision'.*")
import numpy as np
import pandas as pd
from evaluate import ROOT as REL, O as OUT, I,A,B,Y,read as load
COH=REL/'predictions/fivefold'
def save(table,name):
    return ev.save(table,'three_'+name)
import evaluate as ev,grids
from itertools import combinations
M=['RF','CatBoost','TabICLv2']
pairs=list(combinations(M,2))
def assemble():
    h=load(REL/'predictions/held_out.csv')[[I,'split',*M]]
    w=load(REL/'data/wells.csv')[[I,A,B,Y,'G6','mol',*grids.XY,'pinta','berea']]
    for km in grids.SCALES:
        xy=np.floor(w[grids.XY].to_numpy()/(km*1000)).astype(int)
        w[km]=[f'{x}_{y}' for x,y in xy]
    assert np.array_equal(w[B],w[100])
    w['high']=ev.hi(w[Y])
    w['density']=ev.groups(w.groupby(B)[I].transform('size'))
    assert not h.duplicated(['split',I]).any() and np.isfinite(h[M]).all().all()
    assert len(h)==98664 and h.split.nunique()==50
    t=w.merge(h.groupby(I)[M].mean(),on=I,validate='1:1')
    t['appearances']=t[I].map(h.groupby(I).size())
    assert len(t)==9337 and (t.appearances.min(),t.appearances.max())==(3,21)
    old=load(REL/'predictions/mean_predictions.csv').set_index(I).loc[t[I]]
    np.testing.assert_allclose(t[M],old[M],atol=1e-12,rtol=1e-12)
    for m in M:
        t[m+'_mol']=10**t[m]
        t[m+'_sd']=t[I].map(h.groupby(I)[m].std())
    save(t,'well_mean_predictions')
    split=h.merge(w,on=I,validate='m:1')
    save(split[[I,A,B,'split','G6','mol',Y,*M]],'matched_split_predictions')
    groups={'oob50':t}
    for kind in ['spatial','random']:
        x=load(COH/f'oof_C_{kind}.csv')
        x['split']=kind+'_'+x.fold.astype(str)
        z=x[[I,*M,'split']].copy()
        a=w.merge(z,on=I,validate='1:1')
        assert len(a)==9337
        groups[kind+'5']=a
        save(a[[I,A,B,'split','G6','mol',Y,*M]],kind+'_fivefold_predictions')
    return t,split,groups

def weight(z,unit):
    return np.ones(len(z)) if unit=='well' else 1./z.groupby(B)[I].transform('size').to_numpy()

def metrics(z,tag,area,ci=False):
    for unit in ['well','block']:
        weights=weight(z,unit)
        info=dict(design=tag,area=area,weight=unit)
        sc={m:ev.score(z,m,weights) for m in M}
        for m in M: scores.append(dict(**info,model=m,**sc[m]))
        if ci:
            for a,b in pairs:
                ev.models=[a,b]
                try: dist=ev.bootstrap(z,weights)
                finally: ev.models=['RF','TabICLv2']
                for k,s in zip(ev.metrics,dist):
                    direction=-1 if k=='mae_mol_pct' else 1
                    factor=100 if k in ['precision','recall'] else 1
                    diff=(sc[b][k]-sc[a][k])*direction*factor
                    lo,hi=np.nanquantile(s*direction*factor,[.025,.975])
                    boot.append(dict(**info,first=a,second=b,metric=k,gain_second=diff,low=lo,high=hi,n=int(np.isfinite(s).sum())))
def ranking(z,tag,save_masks=False):
    sel=z[[I,A,B,'G6','mol','high',50,25]].copy()
    for m in M:
        masks=grids.choose(z,m)
        for label,mask in masks.items():
            hit=z.high.to_numpy()&mask
            row=dict(design=tag,model=m,strategy=label,k=mask.sum(),hits=hit.sum(),misses=(mask&~hit).sum(),
                     precision=hit.sum()/mask.sum(),recall=hit.sum()/z.high.sum(),
                     hit_regions=z.loc[hit,'G6'].nunique(),hit_blocks=z.loc[hit,B].nunique(),
                     hit_cells50=z.loc[hit,50].nunique(),hit_cells25=z.loc[hit,25].nunique())
            decisions.append(row)
            if save_masks:
                sel[m+'_'+label]=mask
                for g in range(1,7):
                    region=z.G6.to_numpy()==g
                    regrows.append(dict(model=m,strategy=label,region='G'+str(g),selected=sum(mask&region),
                                        hits=sum(hit&region),hit_cells50=z.loc[hit&region,50].nunique()))
        if save_masks:
            order=z.sort_values([m,I],ascending=[False,True])
            for f in (5,10,15,20):
                top=order.head((len(z)*f+99)//100)
                hs=top[top.high]
                sensitivity.append(dict(model=m,pct=f,k=len(top),hits=len(hs),precision=len(hs)/len(top),cells50=hs[50].nunique()))
        elif not tag.startswith('surface_'):
            for label,mask in masks.items():sel[m+'_'+label]=mask
    if not tag.startswith('surface_'):
        for m in M:
            sel[m+'_Threshold']=ev.hi(z[m]).values
        if save_masks:save(sel,'well_choices')
        for a,b in pairs:
            for label in [*grids.RULES,'Threshold']:
                x=sel[a+'_'+label]
                y=sel[b+'_'+label]
                overlap.append(dict(design=tag,first=a,second=b,strategy=label,n_first=x.sum(),n_second=y.sum(),
                                    common=(x&y).sum(),hits_common=(x&y&sel.high).sum(),
                                    first_only_hits=(x&~y&sel.high).sum(),second_only_hits=(~x&y&sel.high).sum()))
def check():
    q=pd.DataFrame(scores)
    b=pd.DataFrame(boot)
    r=pd.DataFrame(decisions)
    for rec in load(OUT/'Table_3_display.csv').itertuples():
        w='well' if rec.weighting=='sample' else 'block'
        us=q[(q.area=='US')&(q.design=='oob50')&(q.weight==w)].set_index('model')
        pair=b[(b.weight==w)&(b.first=='RF')&(b.second=='TabICLv2')&(b.metric==rec.metric)].iloc[0]
        f=100 if rec.metric in ['precision','recall'] else 1
        np.testing.assert_allclose([us.loc[m,rec.metric]*f for m in ['RF','TabICLv2']]+[pair.gain_second,pair.low,pair.high],[rec.rf,rec.tabicl,rec.gain,rec.lower,rec.upper],atol=1e-10,rtol=0)
    archived=load(REL/'predictions/selected_wells.csv').set_index(I)
    picks=load(OUT/'three_well_choices.csv').set_index(I)
    pd.testing.assert_frame_equal(archived,picks.loc[archived.index,archived.columns],check_dtype=False)
    well=q[(q.area=='US')&(q.design=='oob50')&(q.weight=='well')].set_index('model')
    assert well.loc['RF','tp']==1813 and well.loc['TabICLv2','tp']==1917
    for design,vals in [('spatial5',[858,846])]:
        sel=r[(r.design==design)&(r.strategy=='National')].set_index('model')
        assert list(sel.loc[['RF','TabICLv2'],'hits'])==vals
    print('Verified Table 3 estimates and all paired intervals, 9 selection lists and spatial 5-fold hits.')
def consistency():
    q=pd.DataFrame(scores)
    d=pd.DataFrame(decisions)
    out=[]
    def append(w,k,x):
        for a,b in pairs:
            diff=x[b]-x[a]
            if k=='mae_mol_pct':diff=-diff
            assert len(diff)==50
            out.append(dict(weight_or_rule=w,metric=k,first=a,second=b,second_better=(diff>0).sum(),tie=(diff==0).sum(),
                first_better=(diff<0).sum(),mean_first=x[a].mean(),mean_second=x[b].mean(),mean_gain_second=diff.mean()))
    for w in ['well','block']:
        z=q[q.design.str.startswith('surface_')&(q.weight==w)]
        for k in ev.metrics:append(w,k,z.pivot(index='design',columns='model',values=k))
    for rule in grids.RULES:
        z=d[d.design.str.startswith('surface_')&(d.strategy==rule)]
        for k in ['hits','hit_cells50']:append(rule,k,z.pivot(index='design',columns='model',values=k))
    save(out,'paired_holdout_summary')
scores,decisions,boot,regrows,overlap,sensitivity=[],[],[],[],[],[]
def run():
    t,u,groups=assemble()
    for k,z in groups.items():
        metrics(z,k,'US',ci=k=='oob50')
        ranking(z,k,k=='oob50')
    for key,z in t.groupby('G6'):metrics(z,'oob50','G'+str(key))
    for key,z in t.groupby('density'):metrics(z,'oob50','n='+str(key))
    for s,z in u.groupby('split'):
        metrics(z,s,'US')
        ranking(z,s)
    check()
    consistency()
    for name,obj in [('scores',scores),('rankings',decisions)]:
        df=pd.DataFrame(obj)
        mask=df.design.str.startswith('surface_')
        save(df[mask],'split_'+name)
        save(df[~mask],name)
    for name,obj in [('paired_bootstrap',boot),('regional_screening',regrows),('overlap',overlap),('national_fraction',sensitivity)]:
        save(obj,name)
    us=pd.DataFrame(scores)
    us=us[(us.area=='US')&us.design.isin(['oob50','spatial5','random5'])]
    ev.save(us[['design','weight','model','n_wells','n_blocks','r2','mae_mol_pct','precision','recall','tp','fp','fn','tn']],'Table_A4')
if __name__=='__main__':run()
