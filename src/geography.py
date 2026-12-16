"""Audit the geological grouping and nearest training wells from frozen polygon memberships."""
from evaluate import ROOT, O, I, A, B, cfg, read, save
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from pyproj import Geod,Transformer
geo=Geod(ellps='WGS84')
ecef=Transformer.from_crs(4979,4978,always_xy=True)
def setup(d):
    v=d[[A,'Longitude','Latitude']].drop_duplicates()
    w=v.groupby(A).mean()
    w['n_coordinates']=v.groupby(A).size()
    assert w.n_coordinates.value_counts().to_dict()=={1:9323,2:14}
    two=v[v[A].isin(w.index[w.n_coordinates>1])].groupby(A)
    a,b=two.first(),two.last()
    w['spread_m']=0.
    w.loc[a.index,'spread_m']=geo.inv(a.Longitude,a.Latitude,b.Longitude,b.Latitude)[2]
    w[['X','Y','Z']]=np.column_stack(ecef.transform(w.Longitude,w.Latitude,np.zeros(len(w))))
    print('14 APIs with two coordinates; maximum distance (m)',w.spread_m.max(),flush=True)
    save(w.reset_index(),'well_coordinates')
    return w
def nearest(w,train,test,name):
    a,b=w.loc[np.unique(train)],w.loc[np.unique(test)]
    assert set(a.index).isdisjoint(b.index) and len(a)+len(b)==9337
    # Chord distance is a lower bound on surface distance. Expand until no omitted point can win.
    tree=cKDTree(a[['X','Y','Z']])
    k=4
    while True:
        chord,idx=tree.query(b[['X','Y','Z']],k=k)
        dist=geo.inv(np.repeat(b.Longitude.to_numpy(),k),np.repeat(b.Latitude.to_numpy(),k),
              a.Longitude.to_numpy()[idx.ravel()],a.Latitude.to_numpy()[idx.ravel()])[2].reshape(idx.shape)
        pick=np.argmin(dist,axis=1)
        j=np.arange(len(b))
        minimum=dist[j,pick]
        if (minimum<=chord[:,-1]+1e-6).all():break
        k*=2
        assert k<=len(a)
    dest=a.index.to_numpy()[idx[j,pick]]
    assert np.isfinite(minimum).all() and (dest!=b.index).all()
    return pd.DataFrame({'split':name,A:b.index,'nearest_train_api10':dest,'km':minimum/1000})

def partition(x,weights,k):
    """Same 100-start, well-weighted K-means++ as the preliminary feasibility check."""
    rng=np.random.default_rng(42)
    def dist(c):
        return np.sum((x[:,None,:]-c[None,:,:])**2,axis=2)
    def trial():
        c=[x[rng.choice(len(x),p=weights/weights.sum())]]
        for _ in range(k-1):
            prob=weights*dist(np.array(c)).min(axis=1)
            c.append(x[rng.choice(len(x),p=prob/prob.sum())])
        for _ in range(200):
            lab=dist(np.array(c)).argmin(axis=1)
            new=np.array([np.average(x[lab==i],axis=0,weights=weights[lab==i]) for i in range(k)])
            if np.allclose(c,new): break
            c=new
        assert np.array_equal(lab,dist(new).argmin(axis=1))
        return np.sum(weights*dist(new).min(axis=1)),lab,new
    return min((trial() for _ in range(100)),key=lambda t:t[0])


def regions(d):
    xy=['x_epsg5070_m','y_epsg5070_m']
    w=d[[A,B,'basin','domain','G6']+xy].copy()
    assert w.groupby(A)[[B,'basin','domain','G6']].nunique().eq(1).all().all()
    w[xy]=w.groupby(A)[xy].transform('mean')/1000
    w=w.drop_duplicates(A).reset_index(drop=True)
    w['unit']=np.where(w.basin!='OUTSIDE','basin: '+w.basin,'outside: '+w[B]+' | '+w.domain)
    members=pd.get_dummies(w.domain,dtype=float).drop(columns=['OUTSIDE'])
    members.loc[w.domain.eq('OUTSIDE')]=members[w.domain.ne('OUTSIDE')].mean().to_numpy()
    grp=pd.concat([w[xy],members],axis=1).groupby(w.unit,sort=True)
    x=grp.mean()
    assert len(x)==186
    for km in [200,100,300]:
        pts=x.to_numpy(copy=True)
        pts[:,2:]*=km/np.sqrt(2)
        _,lab,_=partition(pts,grp.size().to_numpy(),6)
        ix=w.unit.map(pd.Series(lab,index=x.index)).to_numpy()
        # Labels are arbitrary. Match names only AFTER clustering.
        cross=np.zeros((6,6),dtype=int)
        np.add.at(cross,(w.G6.to_numpy()-1,ix),1)
        _,order=linear_sum_assignment(-cross)
        assigned=np.argsort(order)[ix]+1
        w[f'km_{km}']=assigned
        print(km,'km, reassigned wells:',(assigned!=w.G6).sum())
        if km==200: assert np.array_equal(assigned,w.G6)
    save(w,'geological_regions')

if __name__=='__main__':
    O.mkdir(exist_ok=True)
    d=read('data/samples.csv')
    regions(d)
    p=read('data/test_blocks.csv').set_index(B)
    w=setup(d)
    runs=[]
    for k in cfg['splits']:
        test=d[B].map(p[k]).astype(bool)
        runs.append(nearest(w,d.loc[~test,A],d.loc[test,A],k))
    dist=pd.concat(runs,ignore_index=True)
    ref=read('data/distance_km.csv')
    keys=['split',A]
    pd.testing.assert_frame_equal(dist[ref.columns].sort_values(keys).reset_index(drop=True),
                                  ref.sort_values(keys).reset_index(drop=True),atol=1e-7,rtol=0)
    save(dist,'nearest_wells')
    print('Verified',len(dist),'validation well/holdout distances.')
