"""Run with python allocation.py PATH_TO_USA_Helium_IJER. Requires pandas and numpy."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'src'))
import grids as g
I=g.ID
M=['RF','TabICLv2','CatBoost']
w=g.read(root/'data/wells.csv')[[I,'G6','mol',*g.XY]]
h=g.read(root/'predictions/held_out.csv')[[I,'split',*M]]
assert len(h)==98664 and h.split.nunique()==50 and not h.duplicated([I,'split']).any()
w['high']=w.mol>=.30
w[50]=pd.factorize(pd.MultiIndex.from_frame(w[g.XY]//50000))[0]
a=w.merge(h.groupby(I)[M].mean(),on=I,validate='1:1')
np.testing.assert_allclose(a[M],g.read(root/'predictions/mean_predictions.csv').set_index(I).loc[a[I],M],atol=1e-12,rtol=1e-12)
assert (len(a),a.high.sum(),a[50].nunique(),a.loc[a.high,50].nunique())==(9337,2522,680,195)
z=a.sort_values(["TabICLv2",I],ascending=[False,True])
group=z.groupby("G6")
cells=[]
for b in [0,467,700,934]:
 q,r=divmod(group.size()*b,len(z))
 q.loc[r.sort_values(ascending=False,kind="stable").index[:b-q.sum()]]+=1
 v=group.cumcount()<z.G6.map(q)
 s=z[v|((~v).cumsum()<=934-b)]
 y=s[s.high]
 cells.append(set(y[50]))
 print(b,"G2 selections and hits, %",100*(s.G6==2).mean(),100*(y.G6==2).mean(),"hit cells among selected cells, %",100*y[50].nunique()/s[50].nunique())
print("Common cells",len(cells[2]&cells[3]))
assert len(cells[2]&cells[3])==70
u=pd.read_csv(root/"output"/"allocation.csv")
print(u[u.split!="mean"].groupby(["model","share"]).cells.mean())
