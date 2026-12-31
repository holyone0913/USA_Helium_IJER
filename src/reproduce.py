"""Offline verification of the frozen v22 results, no fitting or network calls."""
import evaluate as ev
import numpy as np
import pandas as pd
from evaluate import read, save, ROOT, O, I, B, A, Y
import wells, fivefold, holdouts, panels_data, grids

def compare():
    paths=sorted((ROOT/'reference').glob('*.csv'))
    for path in paths:
        expected=read(path)
        actual=read(O/path.name)
        if path.stem=='fold_audit':
            expected=expected.sort_values(['case','method','fold']).reset_index(drop=True)
            actual=actual.sort_values(['case','method','fold']).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected,actual,check_dtype=False,check_exact=False,
                                      rtol=1e-10,atol=1e-10,check_like=True,obj=path.name)
    print('Matched',len(paths),'reference files.')

def controls(g):
    summary=[]
    for k in (1,4):
        z=g[g.G6.eq(k)]
        labels=np.searchsorted([.05,.1,.3,1],np.round(z.obs,8),side='right')
        for m in ev.models:
            err=(z[m]-np.log10(z.obs)).groupby(labels).mean().reindex(range(5))
            for i,v in enumerate(err):
                summary.append(dict(region=k,bin=i,model=m,n=int((labels==i).sum()),mean_signed_log_error=v))
    save(summary,'case_errors')
    mean=read('predictions/mean_predictions.csv')
    raw=read('predictions/held_out.csv')
    for m in [*ev.models,'RF20','CatBoost']:
        np.testing.assert_allclose(mean[m],raw.groupby(I)[m].mean().loc[mean[I]],rtol=0,atol=1e-12)
        np.testing.assert_allclose(10**mean[m],mean[m+'_mol'],rtol=1e-12)
    pd.testing.assert_frame_equal(read(O/'mean_predictions_C.csv'),mean.drop(columns=['RF20','RF20_mol','CatBoost','CatBoost_mol','CatBoost_ae']),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
    df=mean[mean.eligible]
    rows=[]
    for m in ['RF20','RF','TabICLv2']:
        top=df.sort_values([m,I],ascending=[False,True]).head(934)
        for k,w in [('well',None),('block',1/df.groupby(B)[I].transform('size'))]:
            rows.append(dict(model=m,weighting=k,**ev.score(df,m,w),
                             top_hits=top.high.sum(),hit_cells_50=g.loc[g[I].isin(top.loc[top.high,I]),['x','y']].floordiv(50).drop_duplicates().shape[0]))
    print(save(rows,'depth_control')[['model','weighting','r2','mae_mol_pct','top_hits','hit_cells_50']].to_string(index=False))

def main():
    if not __debug__:raise SystemExit('Run without -O.')
    O.mkdir(exist_ok=True)
    data=wells.rebuild()
    fivefold.main(data)
    print('Matched fold membership; recomputing bootstrap statistics...',flush=True)
    info=holdouts.materialize(data)
    scores,ci=holdouts.calculate(info)
    holdouts.repeated(info)
    holdouts.ranking(info)
    d,g,u=panels_data.prepare()
    controls(g)
    grids.main()
    save(read('data/predictors.csv'),'Table_2')
    save(scores[(scores['case']=='C')&(scores.scope=='density')],'Table_A1')
    save(scores[scores.scope=='national'],'Table_A3')
    display=read(O/'Table_3.csv')
    display['scope']='national'
    for i,r in display.iterrows():
        factor=100 if r.metric in ('precision','recall') else 1
        sign=-1 if r.metric=='mae_mol_pct' else 1
        display.loc[i,['rf','tabicl']]=[r.rf*factor,r.tabicl*factor]
        display.loc[i,['delta','lower','upper']]=[r.delta*factor*sign,*sorted([r.lower*factor*sign,r.upper*factor*sign])]
    save(display.rename(columns={'delta':'gain'}),'Table_3_display')
    import stability, three_models
    three_models.run()
    import sys, subprocess
    for script in ('allocation.py', 'compare.py'):
        subprocess.run([sys.executable, '-B', str(ROOT/'src'/script), str(ROOT)], check=True)
    compare()

if __name__=='__main__':main()
