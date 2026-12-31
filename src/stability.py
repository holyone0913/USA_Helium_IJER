"""Exploratory split sensitivity. This is not a prediction interval or a probability."""
import numpy as np
import pandas as pd
import evaluate as ev
from evaluate import O as OUT, models as M, I,A,B,Y,read,save
ev.O=OUT
SEED=20261226
models=M
raw=read("predictions/held_out.csv")
d=read(OUT/"primary.csv")
picks=read(OUT/"well_selections.csv").set_index(I)
assert len(d)==len(picks)==9337 and d.eligible.all()
assert not raw.duplicated([I,"split"]).any()
d=d.set_index(I).sort_index()
by=raw.groupby(I)
assert d.appearances.equals(by.size())
np.testing.assert_allclose(d[M],by[M].mean(),rtol=0,atol=1e-12)
labs=d.reset_index()[[I,A,B,"G6","appearances","pinta","az","field","formation","mol","high"]].set_index(I)
labs["riley"]=labs.field.str.upper().eq("RILEY RIDGE")&labs.G6.eq(6)

def rankcorr(a,b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())
def summary(z,m,scope,key):
    err=z.err_log
    y=z.high
    c=z.positive
    return dict(model=m,scope=scope,group=key,n=len(z),blocks=z[B].nunique(),high=y.sum(),
        median_sd=z.sd.median(),p25=z.sd.quantile(.25),p75=z.sd.quantile(.75),
        mean_sd=z.sd.mean(),median_abs_log=err.median(),mae_log=err.mean(),
        mae_mol=z.err_mol.mean(),median_pred=z.pred_mol.median(),median_truth=z.mol.median(),
        factor2=(err>=np.log10(2)).mean(),factor10=(err>=1).mean(),
        rho_abslog=rankcorr(z.sd,err) if len(z)>3 else np.nan,
        rho_mol=rankcorr(z.sd,z.err_mol) if len(z)>3 else np.nan,
        switches=z.crossed.sum(),switch_rate=z.crossed.mean(),always_low=(z.k_high==0).sum(),
        always_high=(z.k_high==z.appearances).sum(),tp=(y&c).sum(),fp=(~y&c).sum(),fn=(y&~c).sum(),
        threshold_errors=(y!=c).sum(),class_error=(y!=c).mean())
rows=[];indiv=[];cases=[];pairs=[]
for m in models:
    z=labs.copy()
    z["model"]=m
    z["sd"]=by[m].std(ddof=1)
    z["pred_log"]=d[m]
    z["pred_mol"]=10.**d[m]
    z["err_log"]=abs(z.pred_log-d[Y])
    z["err_mol"]=abs(z.pred_mol-d.mol)
    z["q"]=pd.qcut(z.sd,4,labels=False)+1
    z["k_high"]=ev.hi(raw[m]).groupby(raw[I]).sum()
    z["positive"]=ev.hi(d[m])
    z["crossed"]=(z.k_high>0)&(z.k_high<z.appearances)
    z["deviation_from_cutoff"]=abs(d[m]-np.log10(.3))
    z["status"]=np.select([z.k_high.eq(0),z.k_high.eq(z.appearances)],["always low","always high"],default="crosses")
    z["bin"]=pd.cut(z.pred_mol,[0,.05,.1,.2,.3,.45,.6,1,np.inf],right=False).astype(str)
    z["times"]=pd.cut(z.appearances,[2,4,7,10,14,21],labels=['3-4','5-7','8-10','11-14','15-21'])
    for rule in ("National","Hybrid","Regional"):
        z[rule]=picks[m+"_"+rule]
        t=z[z[rule]]
        for key,x in [('all',t),*t.groupby('status')]:
            if len(x):
                cases.append(dict(model=m,rule=rule,status=key,n=len(x),hits=x.high.sum(),hit_rate=x.high.mean(),
                            median_sd=x.sd.median(),G2=x.G6.eq(2).sum()))
    for name,sub in [('all',z),("former",z[z.appearances>=5]),("pinta",z[z.pinta]),("AZ_block",z[z.az]),
                     ("riley",z[z.riley]),("outside_G2",z[z.G6!=2]),("excluding_AZ",z[~z.az])]:
        rows.append(summary(sub,m,"sample",name))
    for factor in ("q","G6","status","times","bin","crossed"):
        for k,sub in z.groupby(factor,observed=True):
            rows.append(summary(sub,m,factor,k))
    for k,sub in z.groupby("G6"):
        for q,t in sub.groupby('q'):rows.append(summary(t,m,"regional_quartiles",f"G{k}_Q{q}"))
    # Within each predicted concentration range, compare the two halves of split variability.
    for k,sub in z.groupby("bin"):
        low=sub.sd<=sub.sd.median()
        for tag,t in [("low",sub[low]),("high",sub[~low])]:
            rows.append(summary(t,m,"within_pred",k+"_"+tag))
    indiv.append(z.reset_index())
full=save(pd.concat(indiv,ignore_index=True),"well_stability")
s=save(rows,"stability_summary")
save(cases,"candidate_stability")
print('Prediction stability computed for both primary models.')
# Preserve both models and all wells in each of the 267 resampled blocks.
codes,names=pd.factorize(d[B],sort=True)
nb=len(names)
cnt=np.random.default_rng(SEED).multinomial(nb,np.ones(nb)/nb,size=5000).astype(float)
def totals(a):
    return cnt@np.bincount(codes,weights=np.asarray(a,dtype=float))
def interval(name,obs,bs):
    lo,hi=np.quantile(bs,[.025,.975])
    pairs.append(dict(measure=name,value=obs,lo=lo,hi=hi))
f,r=[g.set_index(I).loc[d.index] for g in indiv]
for name,q in [("sd_RF_minus_Tab",f.sd-r.sd),("switch_RF_minus_Tab",f.crossed.astype(float)-r.crossed),
                ("Tab_lower_sd",(r.sd<f.sd).astype(float))]:
    interval(name,q.mean(),totals(q)/totals(np.ones(len(d))))
    block=q.groupby(d[B]).mean()
    interval("B_"+name,block.mean(),cnt@block.reindex(names).values/nb)
for m,t in zip(M,[f,r]):
    for name,v in [("factor2",t.err_log>=np.log10(2)),("abs_log",t.err_log),("error_at_030",t.high!=t.positive)]:
        v=v.astype(float)
        low=t.q.eq(1);high=t.q.eq(4)
        def avg(sub):
            den=totals(sub)
            return totals(sub*v)/den
        interval(m+"_"+name+"_Q4_minus_Q1",v[high].mean()-v[low].mean(),avg(high)-avg(low))
save(pairs,"stability_bootstrap")
# Fix exposure at three evaluations using paired draws of available splits within each block.
# This does not re-evaluate a model trained on three folds or impose any new eligibility rule.
cube=np.stack([raw.pivot(index=I,columns='split',values=m).loc[d.index].to_numpy() for m in M])
assert np.array_equal(np.isfinite(cube[0]),np.isfinite(cube[1]))
block_first=np.unique(codes,return_index=True)[1]
present=np.isfinite(cube[0,block_first,:])
assert np.array_equal(present[codes],np.isfinite(cube[0]))
rng=np.random.default_rng(SEED)
sim=[]
for i in range(200):
    ix=np.argsort(np.where(present,rng.random(present.shape),np.inf),axis=1)[:,:3]
    values=np.take_along_axis(cube,ix[codes][None,:,:],axis=2)
    assert np.isfinite(values).all()
    for m,v in zip(M,values):
        sd=v.std(axis=1,ddof=1)
        is_high=ev.hi(v)
        sim.append(dict(repetition=i+1,model=m,median_sd=np.median(sd),
            mean_sd=sd.mean(),switches=(is_high.any(axis=1)&~is_high.all(axis=1)).sum(),
            rho=rankcorr(sd,abs(v.mean(axis=1)-d[Y].to_numpy()))))
a=save(sim,"three_draw_check")
assert not a.empty
