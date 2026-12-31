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
rows=[]
for split,t in [('mean',a),*h.merge(w,on=I).groupby('split')]:
 n=(len(t)+9)//10
 for m in M:
  base=g.choose(t,m)
  z=t.sort_values([m,I],ascending=[False,True])
  group=z.groupby('G6')
  for pct in [0,25,50,75,100]:
   b=n*pct//100
   q,r=divmod(group.size()*b,len(t))
   q.loc[r.sort_values(ascending=False,kind='stable').index[:b-q.sum()]]+=1
   v=group.cumcount()<z.G6.map(q)
   mask=v|((~v).cumsum()<=n-b)
   assert mask.sum()==n and v.sum()==b
   if pct%50==0: assert np.array_equal(mask.reindex(t.index),base[g.RULES[pct//50]])
   s=z[mask]; y=s[s.high]; c=y[50].nunique()
   rows.append([split,m,pct,b,n,len(y),s[50].nunique(),c,y.G6.nunique(),100*len(y)/n,100*len(y)/t.high.sum(),100*c/t.loc[t.high,50].nunique()])
df=pd.DataFrame(rows,columns='split model share quota selected hits visited cells regions precision recall coverage'.split())
(root/'output').mkdir(exist_ok=True)
df.to_csv(root/'output'/'allocation.csv',index=False)
print(df.head(15).round(2).to_string(index=False))
for m,x in df.iloc[15:].groupby('model'):
 print(m,(x.pivot(index='split',columns='share',values='cells').diff(axis=1)>0).sum().tolist())
