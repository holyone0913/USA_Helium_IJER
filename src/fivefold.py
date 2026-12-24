"""Pooled out-of-fold scores; match repeated-record fits to well targets for Table A2."""
import math
import numpy as np
import pandas as pd
from evaluate import I,A,B,Y,read,save,models as mods
methods=['spatial','random']
cases=['A','B','C']
def scores(t,m):
    y,p=t[Y].to_numpy(),t[m].to_numpy()
    actual=t.mol.to_numpy()
    high=actual>=.30-1e-12
    pos=p>=np.log10(.30)-1e-12
    tp=int((pos&high).sum())
    k=math.ceil(len(t)*.1)
    rank=np.lexsort((t[I].to_numpy(),-p))[:k]
    hits=rank[high[rank]]
    weights=1/t.groupby(B)[I].transform('size').to_numpy()
    def stats(w):
        mae=np.average(abs(actual-10**p),weights=w)
        r2=1-np.average((p-y)**2,weights=w)/np.average((y-np.average(y,weights=w))**2,weights=w)
        return r2,mae
    r2,mae=stats(None)
    br,bm=stats(weights)
    return dict(N=len(t),wells=t[A].nunique(),blocks=t[B].nunique(),R2=r2,MAE=mae,block_R2=br,block_MAE=bm,
      high=high.sum(),pred_high=pos.sum(),TP=tp,FP=pos.sum()-tp,FN=high.sum()-tp,
      precision=tp/pos.sum(),recall=tp/high.sum(),top_k=k,hits=len(hits),hit_rate=len(hits)/k,
      hit_blocks=t[B].iloc[hits].nunique(),hit_wells=t[A].iloc[hits].nunique(),tie_at_cut=int((p==p[rank[-1]]).sum()))

def assemble(case,method,t,audit):
    z=read('predictions/fivefold/oof_'+case+'_'+method+'.csv')
    assert np.isfinite(z[mods]).all().all()
    for key in [I,A,B,'G6',Y,'mol']:
        pd.testing.assert_series_equal(z[key],t[key],rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(z.fold,t[method+'_fold'])
    assert set(z.fold)==set(range(1,6))
    for fold in range(1,6):
        u,v=z[z.fold!=fold],z[z.fold==fold]
        api,blk=[len(set(u[k]) & set(v[k])) for k in [A,B]]
        assert api==0 and (method=='random' or blk==0)
        audit.append(dict(case=case,method=method,fold=fold,n_train=len(u),n_test=len(v),
            n_api_test=v[A].nunique(),n_blocks_test=v[B].nunique(),shared_api=api,shared_blocks=blk,
            high_test=(v.mol>=.3-1e-12).sum()))
    return z
def bootstrap(base,alt,m):
    # Positive gains favor alt. The block bootstrap conditions on fixed held-out predictions.
    assert np.array_equal(base[A],alt[A]) and np.array_equal(base[Y],alt[Y])
    y=base[Y].to_numpy()
    vals=pd.DataFrame(dict(block=base[B],n=1,y=y,y2=y*y,
      ae=abs(10**base[m]-base.mol)-abs(10**alt[m]-alt.mol),se=(base[m]-y)**2-(alt[m]-y)**2))
    stats=vals.groupby('block').sum()
    rng=np.random.default_rng(20261221)
    g=rng.multinomial(len(stats),np.full(len(stats),1/len(stats)),size=5000)
    result={}
    for wt,x in [('unit',stats),('block',stats.div(stats.n,axis=0))]:
        n,a,b,ea,es=(g@x.to_numpy()).T
        for metric,diff in [('MAE',ea/n),('R2',es/(b-a*a/n))]:
            col=wt+'_'+metric
            result[col+'_low'],result[col+'_high']=np.quantile(diff,[.025,.975])
    return result
def main(cohorts):
    audit=[]
    summary=[]; folds=[]; paired=[]; reg=[]
    for method in methods:
        pred={case:assemble(case,method,cohorts[case],audit) for case in cases}
        for target in ['native','well','deduplicated']:
            matched={}
            for case,t in pred.items():
                if target=='deduplicated' and case not in ('A','B'): continue
                if target!='native':
                    ref=pred['C' if target=='well' else 'B']
                    q=t.set_index(I).loc[ref[I]].reset_index()
                    assert (q[[I,A,B,'fold']]==ref[[I,A,B,'fold']]).all().all()
                    t=ref.copy()
                    t[mods]=q[mods]
                    for m in mods:t[m+'_mol']=10**t[m]
                matched[case]=t
                for m in mods:
                    k=dict(case=case,target=target,method=method,model=m)
                    summary.append(dict(**k,**scores(t,m)))
                    for fold,rows in t.groupby('fold'):
                        folds.append(dict(**k,fold=fold,**scores(rows,m)))
                    if method=='spatial':
                        for region,rows in t.groupby('G6'):
                            reg.append(dict(**k,region=region,**scores(rows,m)))
            if target!='native':
                for x,z in [('A','B'),('B','C'),('A','C')]:
                    if z not in matched:continue
                    for m in mods:
                        a,b=matched[x],matched[z]
                        s0,s1=scores(a,m),scores(b,m)
                        paired.append(dict(target=target,method=method,model=m,base=x,alternative=z,
                            R2_gain=s1['R2']-s0['R2'],MAE_reduction=s0['MAE']-s1['MAE'],
                            block_MAE_reduction=s0['block_MAE']-s1['block_MAE'],hits_gain=s1['hits']-s0['hits'],
                            **bootstrap(a,b,m)))
    s=pd.DataFrame(summary)
    save(s,'Table_A2')
    save(pd.DataFrame(folds),'fold_metrics')
    save(pd.DataFrame(paired),'paired_gain')
    save(pd.DataFrame(audit).sort_values(['case','method','fold'],ascending=[True,False,True]),'fold_audit')
    save(pd.DataFrame(reg),'spatial_regions')
