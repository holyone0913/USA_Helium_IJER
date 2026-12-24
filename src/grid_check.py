"""Audit Fig. A4 coverage and the WGS84 distances with no model or restricted inputs."""
from evaluate import ROOT, read, cfg, A, save, O
from pyproj import Geod, Transformer
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np

def nearest(grid,w):
    proj=Transformer.from_crs(4979,4978,always_xy=True)
    def project(q):
        return np.column_stack(proj.transform(q[:,0],q[:,1],np.zeros(len(q))))
    site=w.groupby(A)[['Longitude','Latitude']].mean().to_numpy()
    lonlat=grid[['lon','lat']].to_numpy()
    geo=Geod(ellps='WGS84')
    tree=cKDTree(project(site))
    def part(q):
        k=4
        while True:
            chord,idx=tree.query(project(q),k=k)
            d=geo.inv(np.repeat(q[:,0],k),np.repeat(q[:,1],k),
                      site[idx.ravel(),0],site[idx.ravel(),1])[2].reshape(idx.shape)
            if (d.min(axis=1)<=chord[:,-1]+1e-6).all():
                return d.min(axis=1)/1000
            k*=2
    with ThreadPoolExecutor(6) as ex:
        return np.concatenate(list(ex.map(part,np.array_split(lonlat,32))))



def check():
    O.mkdir(exist_ok=True)
    a=read('data/samples.csv')
    g=read('grid/estimates_5km.csv.gz')
    x=read('grid/predictors_5km.csv.gz')
    w=read('data/wells.csv')
    assert list(x)==['grid_id',*cfg['public_features']]
    assert g.grid_id.is_unique and g.coverage.value_counts().to_dict()=={1:260784,2:47618,3:3735}
    mask=g.coverage.eq(1)
    assert g.predicted_He_mol_pct.notna().equals(mask) and g.predicted_log10.notna().equals(mask)
    np.testing.assert_array_equal(g.grid_id[mask],x.grid_id)
    np.testing.assert_allclose(g.predicted_He_mol_pct,10**g.predicted_log10,atol=1e-12)
    np.testing.assert_array_equal(g.grid_id,g.row*924+g.col)
    np.testing.assert_array_equal(g.x_epsg5070_m,-2360000+5000*(g.col+.5))
    np.testing.assert_array_equal(g.y_epsg5070_m,3175000-5000*(g.row+.5))
    cats=cfg['categorical']
    unseen=(~x[cats].isin(w[cats].to_dict('list'))).any(axis=1)
    np.testing.assert_array_equal(unseen,g.new_category[mask])
    # Transform the projected centers instead of using rounded exported lon/lat.
    tx=Transformer.from_crs(5070,4326,always_xy=True)
    g['lon'],g['lat']=tx.transform(g.x_epsg5070_m.to_numpy(),g.y_epsg5070_m.to_numpy())
    dist=nearest(g,a)
    print('Maximum CSV rounding difference in km:',np.max(np.abs(g.nearest_well_km.to_numpy()-dist)))
    np.testing.assert_allclose(dist,g.nearest_well_km,rtol=1e-8,atol=1e-6)
    cls=np.where(mask,1+(dist>=100).astype(int)+2*g.new_category.astype(int),0)
    np.testing.assert_array_equal(cls,g.support_class)
    remote=int((mask&(dist>=100)).sum())
    assert remote==125378
    print('WGS84 geodesic: >=100 km:',remote,'/',mask.sum(),'=',round(100*remote/mask.sum(),1),'%')
    save(g.groupby(['coverage','support_class']).size().rename('centers').reset_index(),'grid_audit')

if __name__=='__main__': check()
