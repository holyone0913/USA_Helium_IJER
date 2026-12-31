"""Optional exact split replay, with separate RF, CatBoost and TabICL environments. Never overwrite predictions."""
from pathlib import Path
import os, sys, hashlib, json, argparse
for key in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DO_NOT_TRACK','TRANSFORMERS_OFFLINE'):
    os.environ[key]='1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='3'
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'protocol.json').read_text())
I,A,B,Y='helium_record_id','api10','spatial_block_id',cfg['target']
def read(name):
    return pd.read_csv(ROOT/name,dtype={A:str},float_precision='round_trip')

def mapped(d,train,ft,cats):
    x=d[ft].copy()
    for c in cats:
        v=x[c].fillna('UNKNOWN').astype(str)
        freq=v.iloc[train].value_counts()
        keep=set(freq[freq>=10].index)|({'UNKNOWN','AMBIGUOUS','OUTSIDE'}&set(freq.index))
        x[c]=v.where(v.isin(keep),'OTHER_RARE')
    assert all(not x[c].isna().any() for c in cats)
    return x


def forest(x,tr,te,y):
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestRegressor
    from threadpoolctl import threadpool_limits
    a,b=x.iloc[tr],x.iloc[te]
    cats=cfg['categorical']
    nums=[c for c in x if c not in cats]
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    scale=StandardScaler()
    x=scale.fit_transform(imp.fit_transform(a[nums]))
    z=scale.transform(imp.transform(b[nums]))
    ohe=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32)
    u=np.hstack((x,ohe.fit_transform(a[list(cats)]))).astype('float32')
    v=np.hstack((z,ohe.transform(b[list(cats)]))).astype('float32')
    assert np.isfinite(u).all() and np.isfinite(v).all()
    with threadpool_limits(limits=1):
        model=RandomForestRegressor(**cfg['RF'])
        return model.fit(u,y).predict(v)

def tabicl(x,tr,te,y,path):
    import torch
    from tabicl import TabICLRegressor
    if not torch.cuda.is_available():
        raise RuntimeError('Original inference used CUDA. Use the supplied predictions on CPU.')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.empty_cache()
    model=TabICLRegressor(model_path=path,**cfg['params'])
    model.fit(x.iloc[tr].copy(),y.copy())
    return np.asarray(model.predict(x.iloc[te].copy(),output_type='mean'),dtype=np.float64)

def grid_replay(w, args):
    from external_inputs import complete
    grid=read('grid/predictors_5km.csv.gz')
    meta=dict(cfg['external_inputs'],key='grid_id',matrix_sha256=cfg['grid']['matrix_sha256'])
    grid=complete(grid,args.grid_external,dict(cfg,external_inputs=meta))
    if args.check_inputs:
        print('Grid and observation inputs verified:',len(grid),len(w))
        return
    import torch
    from tabicl import TabICLRegressor
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    np.random.seed(42)
    ft=cfg['features']
    tr=np.arange(len(w))
    x=mapped(pd.concat([w[ft],grid[ft]],ignore_index=True),tr,ft,cfg['categorical'])
    model=TabICLRegressor(model_path=args.checkpoint,**cfg['params'])
    model.fit(x.iloc[tr].copy(),w[Y].to_numpy(copy=True))
    ids=np.random.default_rng(cfg['grid']['permutation_seed']).permutation(len(grid))
    size=cfg['grid']['query_batch']
    pred=np.full(len(grid),np.nan)
    for start in range(0,len(ids),size):
        ix=ids[start:start+size]
        pred[ix]=model.predict(x.iloc[ix+len(w)].copy(),output_type='mean')
    assert np.isfinite(pred).all()
    t=read('grid/estimates_5km.csv.gz').set_index('grid_id').loc[grid.grid_id,['predicted_log10']].copy()
    t['refit']=pred
    t['absolute_log_difference']=abs(t.predicted_log10-pred)
    dest=ROOT/'output/refit'
    dest.mkdir(parents=True,exist_ok=True)
    t.to_csv(dest/'grid.csv',index=True)
    print('Max abs deviation:',t.absolute_log_difference.max())

def main():
    if not __debug__:raise SystemExit('Run without -O.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['RF','RF20','TabICLv2','CatBoost'])
    parser.add_argument('--design',choices=['holdout','random','spatial','grid'],default='holdout')
    parser.add_argument('--case',choices=['A','B','C'],default='C')
    parser.add_argument('--split',type=int)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--external',type=Path,required=True)
    parser.add_argument('--grid-external',type=Path)
    parser.add_argument('--check-inputs',action='store_true')
    args=parser.parse_args()
    if args.design=='grid' and (args.case!='C' or args.model!='TabICLv2' or not args.grid_external or args.split is not None):
        parser.error('Grid requires TabICLv2, C, --grid-external and no split.')
    if args.model=='CatBoost' and args.case!='C':
        parser.error('CatBoost was run on case C only.')
    is_holdout=args.design=='holdout'
    if is_holdout and args.case=='B':parser.error('No 50-holdout run for B.')
    if not is_holdout and args.model=='RF20':parser.error('RF20 is a holdout control only.')
    if args.split is not None and not 1<=args.split<=(50 if is_holdout else 5):
        parser.error('Invalid split number.')
    from external_inputs import complete
    try:
        d=complete(read('data/samples.csv'),args.external,cfg)
    except (OSError,ValueError) as e:
        parser.error(str(e))
    if args.case=='C':
        w=read('data/wells.csv')
        d=d.set_index(I).loc[w[I]].reset_index()
        d[Y]=w[Y]
        d['mol']=w.mol
        assert len(d)==d[A].nunique()==9337
    if args.case=='B':
        l=read('data/lineage.csv')
        np.testing.assert_array_equal(d[I],l[I])
        d=d[l.retained_record_id==d[I]].reset_index(drop=True)
        assert len(d)==10262
    if args.check_inputs and args.design!='grid':
        print('Verified the complete external matrix; aligned',len(d),'rows for',args.case)
        return
    if args.model=='TabICLv2' and not args.check_inputs:
        if not args.checkpoint or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=cfg['sha256']:
            parser.error('Provide the exact checkpoint specified in protocol.json')
    if args.design=='grid':return grid_replay(d,args)
    if is_holdout:
        mask=read('data/test_blocks.csv').set_index(B).loc[d[B]]
        saved=read('predictions/held_out.csv' if args.case=='C' else 'predictions/record_holdouts.csv')
        names=cfg['splits']
    else:
        saved=read(f'predictions/fivefold/oof_{args.case}_{args.design}.csv')
        names=list(range(1,6))
    out=ROOT/'output'/'refit'/args.model/args.case/args.design
    out.mkdir(parents=True,exist_ok=True)
    for j,s in enumerate(names,1):
        if args.split and args.split!=j:continue
        test=mask[s].eq(1) if is_holdout else d[args.design+'_fold'].eq(s)
        tr,te=np.flatnonzero(~test),np.flatnonzero(test)
        for col in ([A] if args.design=='random' else [A,B]):
            assert set(d.iloc[tr][col]).isdisjoint(d.iloc[te][col])
        ref=saved.loc[saved['split' if is_holdout else 'fold']==s,[I,args.model]].copy()
        np.testing.assert_array_equal(d[I].iloc[te],ref[I])
        ft=cfg['features'][:20] if args.model=='RF20' else cfg['features']
        x=mapped(d,tr,ft,cfg['categorical'])
        y=d[Y].iloc[tr].to_numpy(copy=True)
        if args.model=='CatBoost':
            from catboost import CatBoostRegressor
            model=CatBoostRegressor(**cfg['CatBoost'])
            model.fit(x.iloc[tr],d[Y].iloc[tr],cat_features=cfg['categorical'])
            pred=model.predict(x.iloc[te],thread_count=cfg['CatBoost']['thread_count'])
        elif args.model.startswith('RF'):
            pred=forest(x,tr,te,y)
        else:
            pred=tabicl(x,tr,te,y,args.checkpoint)
        assert np.isfinite(pred).all()
        delta=np.abs(ref[args.model].to_numpy()-pred)
        ref['refit']=pred
        ref['absolute_log_difference']=delta
        ref.to_csv(out/(str(s)+'.csv'),index=False)
        print(args.model,s,len(pred),'max abs. log10 deviation:',delta.max(),flush=True)

if __name__=='__main__':main()
