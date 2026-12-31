"""Fixed rankings; change only the reporting grid (EPSG:5070)."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
OUT=OOB=FIG=BASE/'output'
DATA=BASE/'data'
ID, API, BLOCK = 'helium_record_id', 'api10', 'spatial_block_id'
XY = ['x_epsg5070_m', 'y_epsg5070_m']
MODELS = ['TabICLv2', 'RF']
RULES = ['National','Hybrid','Regional']
SCALES = [100, 50, 25]


def read(f, **args):
    return pd.read_csv(f, dtype={API:str}, float_precision='round_trip', **args)


def load():
    wells = read(OOB / 'mean_predictions_C.csv')
    coords = read(DATA / 'samples.csv', usecols=[ID, API, BLOCK, *XY])
    wells = wells.merge(coords, on=[ID, API, BLOCK], validate='1:1')
    assert len(wells)==wells[API].nunique()==9337 and wells[BLOCK].nunique()==267
    assert (wells.high==(wells.mol>=.30)).all()
    assert wells.eligible.all() and (wells.appearances.min(),wells.appearances.max())==(3,21)
    assert np.isfinite(wells[XY]).all().all()
    for km in SCALES:
        ij = np.floor(wells[XY].to_numpy() / (km*1000)).astype(int)
        parent = ij // (100//km)
        assert np.array_equal(parent, wells[BLOCK].str.split('_',expand=True).to_numpy(int))
        wells[km] = [f'{i}_{j}' for i,j in ij]
    elig = wells.loc[wells.eligible].copy()
    assert len(elig)==9337 and elig.high.sum()==2522
    archive=read(BASE/'predictions/selected_wells.csv').set_index(ID).loc[elig[ID]]
    raw = read(OOB / 'held_out_C.csv')
    assert not raw.duplicated([ID,'split']).any()
    assert raw.groupby(ID).size().equals(wells.set_index(ID).appearances.sort_index())
    np.testing.assert_allclose(raw.groupby(ID)[MODELS].mean(), wells.set_index(ID).sort_index()[MODELS], atol=1e-10,rtol=0)
    raw = raw.merge(wells.drop(columns=MODELS), on=ID, validate='m:1')
    assert len(raw)==98664 and raw.split.nunique()==50
    test = read(DATA / 'test_blocks.csv').set_index(BLOCK)
    for split, d in raw.groupby('split'):
        expected = wells.loc[wells[BLOCK].isin(test.index[test[split]==1]),ID]
        assert set(d[ID])==set(expected) and d[BLOCK].nunique()==54
    return elig, archive, raw


def choose(d, model):
    # Reconstruct v10's integer quotas before inspecting any outcomes.
    ranked = d.sort_values([model,ID],ascending=[False,True])
    n = (len(d)+9)//10
    g = ranked.groupby('G6',sort=True)
    pos = g.cumcount()
    masks = {}
    for policy, budget in zip(RULES,[0,n//2,n]):
        q, r = divmod(g.size()*budget,len(d))
        q.loc[r.sort_values(ascending=False, kind='stable').index[:budget-q.sum()]] += 1
        reserved = pos < ranked.G6.map(q)
        assert reserved.sum()==budget
        pick = reserved | ((~reserved).cumsum()<=n-budget)
        assert pick.sum()==n
        masks[policy] = pick.reindex(d.index).to_numpy()
    return masks


def compare(d, masks, km, model, split, region='US'):
    cells = d[km].values
    high = d.high.values
    possible = set(cells[high])
    out = dict(model=model, split=split, grid_km=km, region=region,
               wells=len(d), high_wells=high.sum(), sampled_cells=len(set(cells)),
               high_cells=len(possible))
    hits = {}
    for label, selected in masks.items():
        hit = selected & high
        hits[label] = set(cells[hit])
        out.update({label+'_selected':selected.sum(), label+'_hits':hit.sum(),
                    label+'_selected_cells':len(set(cells[selected])),
                    label:len(hits[label]),
                    label+'_coverage_pct':100*len(hits[label])/len(possible) if possible else np.nan})
    n,h = hits['National'],hits['Hybrid']
    out.update(both=len(n&h), hybrid_only=len(h-n), national_only=len(n-h),
               missed_by_both=len(possible-(n|h)), delta=len(h)-len(n),
               gain_pct=100*(len(h)-len(n))/len(n) if n else np.nan)
    return out


def shifted(d, masks, model, km):
    # Supplement: translate only the reporting grid; same candidates throughout.
    x,y = d[XY].to_numpy().T/(1000*km)
    high = d.high.to_numpy()
    for a in range(10):
        for b in range(10):
            u,v = np.floor(x-a/10).astype(int),np.floor(y-b/10).astype(int)
            cell = (u-u.min())*(np.ptp(v)+1)+v
            n,h = [np.unique(cell[high & masks[k]]).size for k in RULES[:2]]
            yield dict(model=model,grid_km=km,x_shift_km=a*km/10,y_shift_km=b*km/10,
                       National=n,Hybrid=h,delta=h-n)


def save(t, name):
    t.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')


def main():
    elig, archive, raw = load()
    rows, regional, origin, cells = [],[],[],[]
    picks=read(OUT/'primary.csv').set_index(ID).loc[elig[ID]].reset_index()
    for model in MODELS:
        for split, d in [('pooled',elig),*raw.groupby('split')]:
            masks = choose(d,model)
            if split=='pooled':
                for p in RULES:
                    verified = archive[model+'_'+p].to_numpy()
                    assert np.array_equal(verified, masks[p])
                    picks[model+'_'+p] = masks[p]
            for km in SCALES:
                rec = compare(d,masks,km,model,split)
                rows.append(rec)
                if split!='pooled':
                    continue
                for i,g in d.groupby('G6'):
                    m = {p:v[(d.G6==i).values] for p,v in masks.items()}
                    regional.append(compare(g,m,km,model,split,'G'+str(i)))
                origin.extend(shifted(d,masks,model,km))
                z=d[[km,'high',BLOCK]].copy()
                for p,m in masks.items():
                    z[p] = m & d.high
                c=z.groupby(km)[['high',*RULES]].sum()
                c['block100']=z.groupby(km)[BLOCK].first()
                c['n']=z.groupby(km).size()
                c['model'],c['grid_km']=model,km
                assert all((c[p]>0).sum()==rec[p] for p in RULES)
                cells.append(c.rename_axis('cell_id').reset_index())
    t=pd.DataFrame(rows)
    pooled=t[t.split=='pooled'].copy()
    rep=t[t.split!='pooled'].copy()
    assert len(rep)==300 and len(pooled)==6
    assert pooled.groupby('model')[['National_hits','Hybrid_hits','Regional_hits']].nunique().eq(1).all().all()
    save(pooled,'pooled')
    save(rep,'holdouts')
    save(pd.DataFrame(regional),'regions')
    save(pd.concat(cells),'cell_counts')
    save(pd.DataFrame(origin),'grid_origin')
    summary=[]
    for (model,km),r in rep.groupby(['model','grid_km'],sort=False):
        a=r.delta
        assert len(a)==50
        summary.append(dict(model=model,grid_km=km,mean_national=r.National.mean(),
                 mean_hybrid=r.Hybrid.mean(),mean_regional=r.Regional.mean(),mean_delta=a.mean(),
                 median_delta=a.median(),min_delta=a.min(),max_delta=a.max(),
                 wins=(a>0).sum(),ties=(a==0).sum(),losses=(a<0).sum()))
    b=pd.DataFrame(summary)
    save(b,'holdout_summary')
    picks.to_csv(OUT/'well_selections.csv',index=False)
    print('Verified 934 picks per strategy, both primary models, 3 cell sizes, 100 grid alignments.')
