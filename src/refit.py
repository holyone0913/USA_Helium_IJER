"""Optional exact split replay, with separate RF and TabICL environments. Never overwrite predictions."""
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

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['RF','RF20','TabICLv2'])
    parser.add_argument('--split',type=int,choices=range(1,51),metavar='1..50',help='default: all 50')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--external',type=Path,required=True,
                        help='Authorized local CSV with helium_record_id and the nine omitted inputs. See MODEL_REPLAY.md.')
    parser.add_argument('--check-inputs',action='store_true',help='Verify the complete inputs without fitting or loading weights.')
    args=parser.parse_args()
    from external_inputs import complete
    try:
        d=complete(read('data/samples.csv'),args.external,cfg)
    except (OSError,ValueError) as e:
        parser.error(str(e))
    if args.check_inputs:
        print('Input check passed:',len(d),'analyses,',len(cfg['features']),'predictors. No estimator run.')
        return
    if args.model=='TabICLv2':
        if not args.checkpoint or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=cfg['sha256']:
            parser.error('Provide the exact checkpoint specified in protocol.json')
    test=read('data/test_blocks.csv').set_index(B).loc[d[B]]
    saved=read('predictions/held_out.csv')
    out=ROOT/'output'/'refit'/args.model
    out.mkdir(parents=True,exist_ok=True)
    for j,s in enumerate(cfg['splits'],1):
        if args.split and args.split!=j:continue
        tr,te=np.flatnonzero(test[s]==0),np.flatnonzero(test[s]==1)
        for c in [A,B]:assert set(d.iloc[tr][c]).isdisjoint(d.iloc[te][c])
        ref=saved.loc[saved.split==s,[I,args.model]].copy()
        assert np.array_equal(d[I].iloc[te],ref[I])
        ft=cfg['features'][:20] if args.model=='RF20' else cfg['features']
        x=mapped(d,tr,ft,cfg['categorical'])
        y=d[Y].iloc[tr].to_numpy(copy=True)
        pred=forest(x,tr,te,y) if args.model.startswith('RF') else tabicl(x,tr,te,y,args.checkpoint)
        assert np.isfinite(pred).all()
        delta=np.abs(ref[args.model].to_numpy()-pred)
        ref['refit']=pred
        ref['absolute_log_difference']=delta
        ref.to_csv(out/(s+'.csv'),index=False)
        print(args.model,s,len(pred),'max abs. log10 deviation:',delta.max(),flush=True)

if __name__=='__main__':main()
