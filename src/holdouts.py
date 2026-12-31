"""A: analysis, M: analysis fit with well scoring, C: refit on well medians."""
import evaluate as ev
from evaluate import O, I, A, B, Y, read, cfg, models as mods
import numpy as np
import pandas as pd
PCTS=(5,10,15,20)
def output(t,name):
    return ev.save(t,name)
save=output
def materialize(cohorts):
    a,d=cohorts['A'].copy(),cohorts['C'].copy()
    flags=read('data/test_blocks.csv').set_index(B).sum(axis=1)
    for t in (a,d): t['appearances']=t[B].map(flags)
    h=read('predictions/record_holdouts.csv')[['split',I]+mods]
    f=read('predictions/held_out.csv')[[I,'split']+mods]
    output(f,'held_out_C')
    v=h[h[I].isin(d[I])].copy()
    assert v.set_index(['split',I]).index.sort_values().equals(f.set_index(['split',I]).index.sort_values())
    old_count=a.groupby(B).size()
    info={}
    for tag,t,preds in [('C',d,f),('M',d,v),('A',a,h)]:
        t=t[[I,A,B,Y,'G6','mol','appearances','Latitude','Longitude']].copy()
        assert not preds.duplicated(['split',I]).any()
        assert np.array_equal(t.appearances,preds.groupby(I).size().loc[t[I]])
        t['high']=ev.hi(t[Y])
        t['eligible']=t.appearances>=cfg['minimum_holdouts']
        t['size']=t.groupby(B)[I].transform('size')
        t['density']=ev.groups(t['size'])
        t['original_density']=ev.groups(t[B].map(old_count))
        u=preds.merge(t,on=I,validate='m:1')
        t=t.join(preds.groupby(I)[mods].mean(),on=I)
        for r in (t,u):
            for m in mods:
                r[m+'_mol']=10.**r[m]
                r[m+'_ae']=(r[m+'_mol']-r.mol).abs()
            r['gain']=r.RF_ae-r.TabICLv2_ae
        g=t[t.eligible].copy()
        assert (g[A].nunique(),g[B].nunique(),len(g))==(9337,267,10274 if tag=='A' else 9337)
        info[tag]=(t,g,u)
        output(t,'mean_predictions_'+tag)
    return info
def quartets(g):
    yield 'national','US',g
    for b,z in g.groupby('density'):
        yield 'density',b,z
    for k,z in g.groupby('G6'):
        yield 'region','G'+str(k),z
def calculate(info):
    stats=[];cis=[]; cells=[]; influences=[];regions=[]
    for tag,(t,g,u) in info.items():
        groups=list(quartets(g))+[('all','US',t)]+[('fixed_density',b,z) for b,z in g.groupby('original_density')]
        for scope,area,z in groups:
            local=[];limits=[]
            ev.results(z,scope,area,local,limits if scope!='fixed_density' else None)
            gg=z.groupby(B).gain.mean()
            for r in local:
                stats.append(dict(case=tag,**r,improved_blocks=int((gg>0).sum()),median_block_gain=gg.median()))
            for r in limits:
                cis.append(dict(case=tag,**r))
        b=g.groupby(B).agg(n=(I,'size'),wells=(A,'nunique'),density=('density','first'),original_density=('original_density','first'),
             high=('high','sum'),rf=('RF_ae','mean'),tabicl=('TabICLv2_ae','mean'),gain=('gain','mean'))
        b['case']=tag
        cells.append(b.reset_index())
        top=b.nlargest(3,'gain')
        for k in ['US']+ev.bins:
            z=b if k=='US' else b[b.density==k]
            rem=z.drop(index=top.index,errors='ignore')
            influences.append(dict(case=tag,area=k,n=z.n.sum(),blocks=len(z),share_net_gain=z.gain.sum()/b.gain.sum(),
              gain=z.gain.mean(),median_gain=z.gain.median(),num_improved=(z.gain>0).sum(),
              top3_share_national=top.gain.sum()/b.gain.sum(),gain_omitting_top3=rem.gain.mean(),removed=len(z)-len(rem)))
        for k,z in g.groupby('G6'):
            own=(z.gain/z['size']).sum()
            regions.append(dict(case=tag,area='G'+str(k),national_share=own/b.gain.sum(),contribution=own/len(b)))
    raw=save(stats,'scores')
    bounds=save(cis,'bootstrap')
    keyed=raw.set_index(['case','scope','area','weighting','model'])
    display=[]
    for q in cis:
        if q['metric']!='mae_mol_pct':continue
        keys=[q[k] for k in ['case','scope','area','weighting']]
        rf,tab=[keyed.loc[tuple(keys+[m])] for m in mods]
        display.append(dict(zip(['case','scope','area','weighting'],keys),n=rf.n,blocks=rf.n_blocks,high=rf.observed_high,
           RF_R2=rf.r2,Tab_R2=tab.r2,RF_MAE=rf.mae_mol_pct,Tab_MAE=tab.mae_mol_pct,
           gain=-q['delta'],low=-q['upper'],high95=-q['lower'],improved_blocks=rf.improved_blocks,
           RF_P=rf.precision,Tab_P=tab.precision,RF_R=rf.recall,Tab_R=tab.recall,RF_TP=rf.tp,Tab_TP=tab.tp,RF_FP=rf.fp,Tab_FP=tab.fp))
    view=save(display,'comparison')
    for scope in ['national','density','region','all']:
        output(view[view.scope==scope],scope)
    output(pd.concat(cells,ignore_index=True),'case_blocks')
    save(influences,'influence')
    save(regions,'regional_share')
    return raw,bounds
def repeated(info):
    per=[]; win=[]
    for tag,(_,g,u) in info.items():
        for s,z in u.groupby('split'):
            ev.results(z,s,'US',per)
            for scope,area,t in quartets(z):
                win.append(dict(case=tag,split=s,scope=scope,area=area,n=len(t),sample=t.gain.mean(),block=t.groupby(B).gain.mean().mean()))
        for r in per:
            if 'case' not in r:r['case']=tag
    save(per,'split_scores')
    freq=save(win,'split_mae_gains')
    out=[]
    for key,v in freq.groupby(['case','scope','area']):
        for w in ['sample','block']:
            diff=v[w]
            out.append(dict(case=key[0],scope=key[1],area=key[2],weighting=w,available=len(diff),
                wins=(diff>1e-12).sum(),ties=(diff.abs()<=1e-12).sum(),losses=(diff< -1e-12).sum(),mean=diff.mean(),median=diff.median()))
    save(out,'mae_wins')
def ranking(info):
    rows=[];reg=[];choices=[];overlap=[]
    for tag,(_,g,u) in info.items():
        for s,z in [('pooled',g),*u.groupby('split')]:
            ordered={m:z.sort_values([m,I],ascending=[False,True]) for m in mods}
            for pct in PCTS:
                k=(len(z)*pct+99)//100
                for m,order in ordered.items():
                    top=order.iloc[:k]
                    h=top[top.high]
                    label=dict(case=tag,split=s,pct=pct,model=m)
                    rows.append(dict(**label,n=len(z),selected=k,hits=len(h),rate=len(h)/k,
                          recall=len(h)/z.high.sum() if z.high.any() else np.nan,wells=top[A].nunique(),
                          hit_wells=h[A].nunique(),blocks=top[B].nunique(),hit_blocks=h[B].nunique()))
                    if s!='pooled':continue
                    for i in range(1,7):
                        reg.append(dict(**label,region=i,selected=(top.G6==i).sum(),hits=(h.G6==i).sum(),hit_blocks=h.loc[h.G6==i,B].nunique()))
                    if pct==10:
                        c=top[[I,A,B,'G6','high','mol',m+'_mol']].rename(columns={m+'_mol':'predicted_mol'}).copy()
                        c['rank']=np.arange(1,k+1)
                        c['case']=tag;c['model']=m
                        choices.append(c)
                if s=='pooled':
                    f,r=[order.head(k) for order in ordered.values()]
                    overlap.append(dict(case=tag,pct=pct,common_rows=len(set(f[I])&set(r[I])),common_wells=len(set(f[A])&set(r[A])),common_blocks=len(set(f[B])&set(r[B]))))
    v=save(rows,'selection_all')
    save(reg,'selection_regions')
    save(overlap,'overlap')
    output(pd.concat(choices,ignore_index=True),'top10_candidates')
    output(v[v.split=='pooled'],'selection')
    stat=[]
    for (case,pct),z in v[v.split!='pooled'].groupby(['case','pct']):
        for metric in ['hits','hit_blocks','rate']:
            p=z.pivot(index='split',columns='model',values=metric)
            diff=p.TabICLv2-p.RF
            stat.append(dict(case=case,pct=pct,metric=metric,RF=p.RF.mean(),TabICLv2=p.TabICLv2.mean(),
                            delta=diff.mean(),wins=(diff>0).sum(),ties=(diff==0).sum(),losses=(diff<0).sum()))
    save(stat,'selection_repeat')
    return v
