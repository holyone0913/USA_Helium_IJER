"""Recalculate IJER tables and figure data using archived spatially held-out predictions."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'output'
cfg=json.loads((ROOT/'protocol.json').read_text())
I,A,B,Y='helium_record_id','api10','spatial_block_id',cfg['target']
models=['RF','TabICLv2']
metrics=['r2','mae_mol_pct','precision','recall']
bins=['1-9','10-49','50-99','100+']
regions=['Western and central Rockies','Central Plains','South and Gulf Coast','East','Southwest','Northern Rockies']
CUTOFF=np.log10(cfg['high_mol'])
TOL=1e-12

def read(path):
    return pd.read_csv(ROOT/path,dtype={A:str},float_precision='round_trip')

def hi(y):return y>=CUTOFF-TOL
def save(t,name):
    if not isinstance(t,pd.DataFrame):t=pd.DataFrame(t)
    t.to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
    return t
def groups(z):
    return pd.cut(z,[0,9,49,99,np.inf],labels=bins).astype(str)

def div(x,y):
    return x/y if y>0 else np.nan

def score(t,pred,weights=None):
    y=t[Y].to_numpy()
    yhat=t[pred].to_numpy()
    y0=10.**y
    yp=10.**yhat
    a=y>=CUTOFF-TOL
    h=yhat>=CUTOFF-TOL
    tp=(a&h).sum()
    fp=(~a&h).sum()
    fn=(a&~h).sum()
    average=lambda x: np.average(x,weights=weights)
    r2=lambda v,p:1-div(average((v-p)**2),average((v-average(v))**2))
    return dict(n=len(t),n_wells=t[A].nunique(),n_blocks=t[B].nunique(),
                positive_blocks=t.loc[a,B].nunique(),observed_high=a.sum(),predicted_high=h.sum(),
                tp=tp,fp=fp,fn=fn,tn=(~a&~h).sum(),
                r2=r2(y,yhat),mae_mol_pct=average(abs(yp-y0)),
                precision=div(average(a&h),average(h)),recall=div(average(a&h),average(a)),
                f1=div(2*average(a&h),average(a)+average(h)),mae_log10=average(abs(y-yhat)),
                r2_mol_pct=r2(y0,yp),rmse_log10=np.sqrt(average((y-yhat)**2)))


def cohort():
    d=read('data/samples.csv')
    p=read('data/test_blocks.csv').set_index(B)
    h=read('predictions/held_out.csv')
    assert len(d)==d[I].nunique()==10274 and d[A].nunique()==9337
    assert len(p)==267 and p.index.is_unique and set(p.index)==set(d[B])
    assert p.columns.tolist()==cfg['splits'] and p.isin([0,1]).all().all()
    assert len(h)==108106 and not h.duplicated(['split',I]).any()
    assert np.isfinite(h[models+['RF20']]).all().all()
    assert read('data/predictors.csv').input_name.tolist()==cfg['features']
    linkage=read('data/depth_linkage.csv').set_index(I)
    assert linkage.index.is_unique and len(linkage)==10279 and linkage.LandSurf_elev_m.isna().sum()==5
    assert set(linkage.dropna(subset=['LandSurf_elev_m']).index)==set(d[I])
    cells=linkage.loc[d[I]]
    np.testing.assert_allclose((cells.LandSurf_elev_m-cells.TopBsmt_alt_m)/1000,d.usgs_basement_depth_km,atol=1e-10,rtol=0)
    d['sample_count']=d.groupby(B)[I].transform('size')
    d['density']=groups(d.sample_count)
    d['oob_count']=d[B].map(p.sum(axis=1))
    d['eligible']=d.oob_count>=cfg['minimum_holdouts']
    d['obs']=10.**d[Y]
    d['x'],d['y']=d.x_epsg5070_m/1000,d.y_epsg5070_m/1000
    d['high']=hi(d[Y])
    with np.load(ROOT/'data/maps/depth.npz') as grid:
        ex=grid['extent']
        ys=np.floor((d.y-ex[2])/2.5).astype(int)
        xs=np.floor((d.x-ex[0])/2.5).astype(int)
        np.testing.assert_allclose(grid['depth'][ys,xs],d.usgs_basement_depth_km,rtol=1e-6)
    audits=[]
    for k in cfg['splits']:
        test=d[B].map(p[k]).astype(bool)
        tr,te=d[~test],d[test]
        assert tr[B].nunique()==213 and te[B].nunique()==54
        for col in [A,B]: assert set(te[col]).isdisjoint(tr[col])
        assert np.array_equal(te[I],h.loc[h.split==k,I])
        audits.append(dict(split=k,train=len(tr),test=len(te),train_blocks=213,test_blocks=54,
                           held_out_wells=te[A].nunique(),shared_wells=0,shared_blocks=0))
    save(audits,'split_audit')
    agg=h.groupby(I)
    np.testing.assert_array_equal(d.oob_count,agg.size().loc[d[I]])
    u=h.merge(d,on=I,validate='m:1')
    km=read('data/distance_km.csv')
    assert len(km)==98664 and km.km.ge(0).all()
    u=u.merge(km,on=['split',A],validate='m:1')
    assert len(u)==len(h)
    save(km[km.split==cfg['splits'][0]][['km']],'dist1')
    for m in models+['RF20']:
        d[m]=d[I].map(agg[m].mean())
        for t in [d,u]:
            t[m+'_ae']=abs(10.**t[m]-t.obs)
    for t in [d,u]:t['mae_gain']=t.RF_ae-t.TabICLv2_ae
    d['w_sample']=d.eligible.astype(int)
    d['w_block']=d.w_sample/d.sample_count
    d['observed_mol_pct']=d.obs
    for m in models:d[m+'_mol_pct']=10.**d[m]
    ref=read('predictions/mean_predictions.csv')
    pd.testing.assert_frame_equal(d[ref.columns],ref,check_dtype=False,rtol=1e-12,atol=1e-12)
    save(d[['x','y','obs','G6']],'map_samples')
    save(d[ref.columns.tolist()+['RF20']],'mean_predictions')
    return d,u,p

def bootstrap(g,w):
    # Jointly resample entire occupied blocks, keeping predictions fixed.
    codes,names=pd.factorize(g[B],sort=True)
    n=len(names)
    cnt=np.random.default_rng(cfg["bootstrap_seed"]).multinomial(n,np.ones(n)/n,size=cfg["bootstrap_draws"]).astype(float)
    def total(v):return cnt@np.bincount(codes,weights=np.asarray(v)*w)
    sw=total(np.ones(len(g)))
    y=g[Y].to_numpy()
    den=total(y*y)-total(y)**2/sw
    a=hi(y)
    out=[]
    for m in models:
        p=g[m].to_numpy()
        h=hi(p)
        tp=total(a&h)
        with np.errstate(divide='ignore',invalid='ignore'):
            out.append(np.array([1-total((p-y)**2)/den,total(abs(10**p-10**y))/sw,tp/total(h),tp/total(a)]))
    return out[1]-out[0]

def results(g,scope,area,stats,ci=None,by_api=False):
    rows=[]
    for unit in ['sample','block']+(['api'] if by_api else []):
        w=np.ones(len(g)) if unit=='sample' else 1/g.groupby(B if unit=='block' else A)[I].transform('size').to_numpy()
        tag=dict(scope=scope,area=area,weighting=unit)
        sc=[score(g,m,w) for m in models]
        for m,s in zip(models,sc):
            row={**tag,'model':m,**s}
            if unit=='sample':
                k=int(np.ceil(.1*len(g)))
                top=g.sort_values([m,I],ascending=[False,True]).head(k)
                row.update(k=k,top_hits=int(hi(top[Y]).sum()),top_precision=hi(top[Y]).mean())
            stats.append(row)
        if ci is None:continue
        dif=bootstrap(g,w)
        for key,vals in zip(metrics,dif):
            vals=vals[np.isfinite(vals)]
            low,up=np.quantile(vals,[.025,.975]) if len(vals) else (np.nan,np.nan)
            x,y=sc[0][key],sc[1][key]
            ci.append(dict(**tag,metric=key,rf=x,tabicl=y,delta=y-x,lower=low,upper=up,n_valid=len(vals)))
def areas(g):
    yield 'US',g
    for k,t in g.groupby('density'):yield k,t
def repeated(u):
    rows=[]
    for s,t in u.groupby('split'):
        for k,g in areas(t):
            if len(g)>1:results(g,s,k,rows)
    split=save(rows,'by_split')
    summ=[]
    for (k,w),t in split.groupby(['area','weighting']):
        for met in metrics+(['top_hits'] if w=='sample' else []):
            a=t.pivot(index='scope',columns='model',values=met).dropna()
            delta=a.TabICLv2-a.RF
            gain=delta*(-1 if met=='mae_mol_pct' else 1)
            summ.append(dict(area=k,weighting=w,metric=met,rf=a.RF.mean(),tabicl=a.TabICLv2.mean(),avg_delta=delta.mean(),
                median_delta=delta.median(),wins=(gain>1e-12).sum(),ties=(abs(gain)<=1e-12).sum(),losses=(gain< -1e-12).sum(),n_valid=len(gain)))
    return save(summ,'repeat_summary')

km_bins=[0,10,25,50,75,100,np.inf]
labels=['0-10','10-25','25-50','50-75','75-100','100+']
stats=[];intervals=[];freq=[]
def compare(t,kind,k,weightings=('sample','block'),ci=True):
    codes,names=pd.factorize(t[B],sort=True)
    n=len(names)
    if ci:
        cnt=np.random.default_rng(cfg["bootstrap_seed"]).multinomial(n,np.ones(n)/n,size=cfg["bootstrap_draws"]).astype(float)
    for unit in weightings:
        if unit=='sample':w=np.ones(len(t))
        else:w=1/t.groupby({'block':B,'API10':A,'record':I}[unit])[I].transform('size').to_numpy()
        row=dict(kind=kind,group=k,weight=unit,n=len(t),records=t[I].nunique(),wells=t[A].nunique(),blocks=n)
        q=[score(t,m,w) for m in models]
        for metric in metrics:
            x,y=[v[metric] for v in q]
            row.update({'rf_'+metric:x,'icl_'+metric:y,'gain_'+metric:(y-x)*(-1 if metric=='mae_mol_pct' else 1)})
        row['observed_high']=q[0]['observed_high']
        gg=t.groupby(B).mae_gain.mean()
        row['improved_blocks']=(gg>0).sum()
        row['median_block_gain']=gg.median()
        stats.append(row)
        if not ci:continue
        # Repeated measurements travel with their 100 km block.
        def total(x):return cnt@np.bincount(codes,weights=np.asarray(x)*w)
        y=t[Y].to_numpy()
        sw=total(np.ones(len(t)))
        sy=total(y*y)-total(y)**2/sw
        for metric,vals in [('mae_mol_pct',total(t.mae_gain)/sw),
             ('r2',total((t.RF-y)**2-(t.TabICLv2-y)**2)/np.where(sy<=1.e-10,np.nan,sy))]:
            lo,up=np.nanquantile(vals,[.025,.975])
            intervals.append(dict(kind=kind,group=k,weight=unit,metric=metric,gain=row['gain_'+metric],
                              lower=lo,upper=up,n_bootstrap=np.isfinite(vals).sum()))
def repetition(v,kind,k):
    for unit in ['sample','block']:
        x=(v.groupby('split').mae_gain.mean() if unit=='sample' else
           v.groupby(['split',B]).mae_gain.mean().groupby(level=0).mean())
        freq.append(dict(kind=kind,group=k,weight=unit,splits=len(x),lower_mae=(x>0).sum(),median_gain=x.median(),mean_gain=x.mean()))


def tables(d,g,u):
    t1,t4,more=[],[],[]
    for j in [1,2,3,4,5,6,0]:
        s=d[d.G6==j] if j else d
        t=g[g.G6==j] if j else g
        q=s.obs.quantile([.25,.5,.75]).to_numpy()
        bs=s[s.basin!='OUTSIDE'].basin.value_counts().head(2)
        reg=f'G{j}' if j else 'Total'
        t1.append(dict(region=reg,name=regions[j-1] if j else 'National',n=len(s),wells=s[A].nunique(),
                blocks=s[B].nunique(),q1=q[0],median=q[1],q3=q[2],high=int(s.high.sum()),high_pct=s.high.mean()*100,
                primary_n=len(t),leading_basins='; '.join(bs.index) if j else ''))
        if j:
            compare(t,'G6',j)
            repetition(u[u.G6==j],'G6',j)
        for m in models:
            z=score(t,m)
            wb=1/t.groupby(B)[I].transform('size')
            b=score(t,m,wb)
            t4.append(dict(region=reg,model=m,n=len(t),blocks=t[B].nunique(),high=z['observed_high'],
                       TP=z['tp'],FP=z['fp'],FN=z['fn'],TN=z['tn'],sample_r2=z['r2'],sample_mae=z['mae_mol_pct'],
                       block_r2=b['r2'],block_mae=b['mae_mol_pct']))
    save(t1,'Table_1')
    save(t4,'Table_4')
    save(read('data/predictors.csv'),'Table_2')
    rows,ci=[],[]
    for scope,q in [('primary',g),('all',d)]:
        for area,t in areas(q):results(t,scope,area,rows,ci if area=='US' else None,by_api=area=='US')
    long=save(rows,'sensitivity')
    tab=save(pd.DataFrame(ci).query("scope=='primary' and weighting!='api'"),'Table_3')
    save(tab,'paired_bootstrap')
    # Table 3 source stores raw TabICLv2 minus RF differences. Reverse MAE in the presentation layer.
    shown=tab.copy()
    ix=shown.metric=='mae_mol_pct'
    shown.loc[ix,['delta','lower','upper']]=-shown.loc[ix,['delta','upper','lower']].values
    shown.loc[shown.metric.isin(['precision','recall']),['rf','tabicl','delta','lower','upper']]*=100
    save(shown.rename(columns={'delta':'gain'}),'Table_3_display')
    a1=long.query("scope=='primary' and area!='US' and weighting!='api'")
    save(a1,'Table_A1')
    for m in ['RF20','RF','TabICLv2']:
        k=int(np.ceil(len(g)*cfg['top_fraction']))
        picks=g.sort_values([m,I],ascending=[False,True]).head(k)
        more.append(dict(model=m,top_count=k,top_hits=picks.high.sum(),**score(g,m)))
    assert [r['top_hits'] for r in more]==[961,895,960]
    save(more,'RF_depth_comparison')

def diagnostics(d,g,u,p):
    b=d.groupby(B).agg(eligible=('eligible','first'),n=(I,'size'),density=('density','first'),gain=('mae_gain','mean'))
    b['test1']=p[cfg['splits'][0]].astype(bool)
    b[['grid_x','grid_y']]=b.index.str.split('_',expand=True).to_frame(index=False).astype(int).values
    save(b.reset_index(),'cells')
    save(b.reset_index(),'by_block')
    v=b[b.eligible]
    dens=[]
    for k in bins:
        t=v[v.density==k]
        dens.append(dict(density=k,n=t.n.sum(),blocks=len(t),sample_weight=t.n.sum()/len(g),block_weight=len(t)/len(v),
            gain_block=t.gain.mean(),fraction_net_block_gain=t.gain.sum()/v.gain.sum()))
    save(dens,'density_contributions')
    save(v.nlargest(3,'gain').reset_index(),'largest_gains')
    save(g.groupby(['G6',B],as_index=False).agg(n=(I,'size'),gain=('mae_gain','mean')),'within_region_blocks')
    cases=read('data/case_metadata.csv').merge(g,on=I,validate='1:1')
    assert len(cases)==32 and cases.pinta.sum()==17 and cases.berea.sum()==12
    assert cases.field.eq('PINTA DOME').equals(cases.pinta)
    save(cases,'case_predictions')
    sparse=v[v.n<10]
    removed=sparse.drop(v.nlargest(3,'gain').index)
    save([dict(blocks=len(t),median_gain=t.gain.median(),mean_gain=t.gain.mean(),
               fraction_of_net_gain=t.gain.sum()/v.gain.sum()) for t in [sparse,removed]],'sparse_influence')
    cases_out=[]
    for label,t in [('G4_excluding_Berea',g[(g.G6==4)&~g.berea]),('Berea',g[g.berea]),
                    ('Pinta_block',g[g.az]),('100km_all',u[u.km>=100]),
                    ('100km_without_Pinta_block',u[(u.km>=100)&~u.az])]:
        for m in models:
            cases_out.append(dict(area=label,model=m,median_obs=t.obs.median(),median_pred=(10.**t[m]).median(),
                                  block_mae=t.groupby(B)[m+'_ae'].mean().mean(),**score(t,m)))
    save(cases_out,'case_summary')
    summary=repeated(u)
    save(summary.query("area=='US'"),'holdout_stats')
    raw=read('output/by_split.csv')
    hits=raw.query("area=='US' and weighting=='sample'").pivot(index='scope',columns='model',values='top_hits')
    hits['diff']=hits.TabICLv2-hits.RF
    save(hits.reset_index(),'top_splits')
    screen=[]
    counts=pd.DataFrame(index=v.index)
    for m in models:
        picks=g.sort_values([m,I],ascending=[False,True]).head(int(np.ceil(cfg['top_fraction']*len(g))))
        screen.append(dict(model=m,chosen=len(picks),high=picks.high.sum(),blocks=picks[B].nunique()))
        g[m+'_selected']=g[I].isin(picks[I])
        counts[m+'_chosen']=picks.groupby(B).size().reindex(counts.index,fill_value=0)
        counts[m+'_tp']=picks.groupby(B).high.sum().reindex(counts.index,fill_value=0)
        counts[m+'_fp']=counts[m+'_chosen']-counts[m+'_tp']
    save(g,'primary')
    save(screen,'top_hits')
    save(counts.reset_index(),'top_blocks')
    u['band']=pd.cut(u.km,km_bins,labels=labels,right=False)
    for key,t in u.groupby('band',observed=True):compare(t,'distance',key)
    for key,t in [('under_50',u[u.km<50]),('at_least_50',u[u.km>=50])]:
        for label,z in [('sparse',t[t.sample_count<10]),('other',t[t.sample_count>=10])]:
            compare(z,'pooled_'+label,key)
    save(stats,'all_contrasts')
    ci=save(intervals,'paired_intervals')
    save(ci[ci.metric=='mae_mol_pct'],'Figure_5_6')
    save(freq,'repeat_wins')

def audit():
    for name,keys in {'Table_1':['region'],'Table_3':['weighting','metric'],'Table_4':['region','model'],
                      'Table_A1':['area','weighting','model'],'top_hits':['model'],'by_block':[B],
                      'Figure_5_6':['kind','group','weight'],'top_splits':['scope']}.items():
        expected=read('reference/'+name+'.csv').set_index(keys).sort_index()
        actual=read('output/'+name+'.csv').set_index(keys).sort_index()
        pd.testing.assert_frame_equal(expected,actual[expected.columns],check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-10)
        print('Matched:',name,len(actual))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O so data checks remain active.')
    O.mkdir(exist_ok=True)
    d,u,p=cohort()
    g=d[d.eligible].copy()
    assert len(g)==10046 and g[A].nunique()==9115 and g[B].nunique()==263
    tables(d,g,u)
    diagnostics(d,g,u,p)
    audit()
