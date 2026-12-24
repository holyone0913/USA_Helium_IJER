"""Rebuild the well-level evaluation set from original USGS observation fields."""
import numpy as np
import pandas as pd
from evaluate import ROOT, I, A, B, Y, read, cfg, save

def rebuild():
    d=read('data/samples.csv')
    raw=pd.read_csv(ROOT/'data/observations.csv',dtype=str,keep_default_na=False)
    ids=raw.pop(I).astype(int)
    assert ids.equals(d[I]) and d[I].is_unique and d[A].equals(raw['API Number'])
    assert len(d)==10274 and len(raw.columns)==9 and d[A].str.fullmatch('[0-9]{10}').all()
    for k in ('Longitude','Latitude'):
        np.testing.assert_allclose(d[k], raw[k].astype(float),atol=1e-7,rtol=0)
    np.testing.assert_allclose(d.mol,raw.Helium.astype(float),atol=1e-14,rtol=0)
    np.testing.assert_allclose(d[Y],np.log10(d.mol),atol=1e-12,rtol=0)
    retained=ids.groupby([raw[k] for k in raw]).transform('min')
    b=d[retained.eq(ids)].copy()
    assert len(b)==10262 and retained[retained.ne(ids)].nunique()==10
    counts=b.groupby([A,'Longitude','Latitude'])[I].transform('size')
    reps=b[counts.eq(counts.groupby(b[A]).transform('max'))].sort_values(I).drop_duplicates(A)
    w=reps.reset_index(drop=True).copy()
    grouped=b.groupby(A)
    w['mol']=w[A].map(grouped.mol.median())
    w[Y]=np.log10(w.mol)
    w['n_source']=w[A].map(grouped.size())
    w['coordinate_count']=w[A].map(b.drop_duplicates([A,'Longitude','Latitude']).groupby(A).size())
    links=read('data/lineage.csv')
    np.testing.assert_array_equal(links.retained_record_id,retained)
    np.testing.assert_array_equal(links.representative_id,d[A].map(w.set_index(A)[I]))
    pd.testing.assert_frame_equal(w,read('data/wells.csv'),rtol=1e-13,atol=1e-13,check_dtype=False)
    assert len(w)==w[A].nunique()==9337 and (w.coordinate_count>1).sum()==14
    assert (w.n_source==2).sum()==539 and (w.mol>=.30).sum()==2522
    assert d.groupby(A)[[B,'G6','random_fold','spatial_fold']].nunique().eq(1).all().all()
    assert d.groupby(B).spatial_fold.nunique().eq(1).all()
    flags=read('data/test_blocks.csv').set_index(B)[cfg['splits']]
    assert flags.shape==(267,50) and flags.isin([0,1]).all().all() and flags.sum().eq(54).all()
    audit=[]
    for label,t in [('record_holdouts',d),('held_out',w)]:
        pred=read('predictions/'+label+'.csv')
        assert pred.split.isin(flags.columns).all() and not pred.duplicated(['split',I]).any()
        assert np.isfinite(pred[['RF','TabICLv2','RF20']]).all().all()
        for s in flags:
            te=t[B].map(flags[s]).astype(bool)
            test,train=t[te],t[~te]
            assert all(set(test[col]).isdisjoint(train[col]) for col in [B,A])
            np.testing.assert_array_equal(test[I],pred.loc[pred.split==s,I])
            if label=='held_out':
                audit.append(dict(split=s,train_wells=len(train),test_wells=len(test),
                  train_blocks=train[B].nunique(),test_blocks=test[B].nunique(),shared_api=0,
                  shared_blocks=0,test_high=(test.mol>=.30).sum(),old_test_records=d[B].map(flags[s]).sum()))
    save(audit,'split_audit')
    return {'A':d,'B':b.reset_index(drop=True),'C':w}
