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
